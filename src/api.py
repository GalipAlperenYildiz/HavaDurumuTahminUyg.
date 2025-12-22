"""
FastAPI service for weather classification
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import torch
import io
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from models import get_model, get_device
from infer import preprocess_image
import torchvision.transforms as transforms

app = FastAPI(
    title="Weather Classification API",
    description="API for classifying weather conditions from images",
    version="1.0.0"
)

# Global variables
model = None
device = None
class_names = None
checkpoint_path = "models/best_efficientnet_b0_pretrained.pth"

# Doğru dataset mapping: 0=cloudy, 1=sunny, 2=rainy, 3=snowy, 4=foggy
CORRECT_CLASS_NAMES = ["cloudy", "sunny", "rainy", "snowy", "foggy"]


def load_model():
    """Load model on startup"""
    global model, device, class_names
    
    device = get_device("auto")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    
    model = get_model(
        model_name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Doğru dataset mapping: 0=cloudy, 1=sunny, 2=rainy, 3=snowy, 4=foggy
    # Model'in output index'leri dataset klasör numaralarına karşılık geliyor
    class_names = CORRECT_CLASS_NAMES
    
    print(f"Model loaded: {config['model']['name']}")
    print(f"Device: {device}")
    print(f"Classes: {class_names}")


@app.on_event("startup")
async def startup_event():
    """Load model when API starts"""
    load_model()


@app.get("/")
async def root():
    """API root endpoint"""
    return {
        "message": "Weather Classification API",
        "version": "1.0.0",
        "endpoints": {
            "/predict": "POST - Upload image for classification",
            "/health": "GET - Health check",
            "/info": "GET - Model information"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.get("/info")
async def info():
    """Get model information"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_path": checkpoint_path,
        "device": str(device),
        "classes": class_names,
        "num_classes": len(class_names)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predict weather class from uploaded image
    
    Args:
        file: Image file (jpg, png, jpeg)
    
    Returns:
        JSON with predicted class, confidence, and all class probabilities
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Validate file type
    if not file.content_type or not file.content_type.startswith('image/'):
        # Try to validate by extension if content_type is missing
        file_ext = Path(file.filename).suffix.lower() if file.filename else ""
        valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
        if file_ext not in valid_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid file type. Expected image file (jpg, png, jpeg, bmp, webp)."
            )
    
    try:
        # Read and validate file size (max 10MB)
        contents = await file.read()
        if len(contents) > 10 * 1024 * 1024:  # 10MB
            raise HTTPException(
                status_code=400,
                detail="File too large. Maximum size is 10MB."
            )
        
        if len(contents) == 0:
            raise HTTPException(
                status_code=400,
                detail="Empty file."
            )
        
        # Try to open and validate image
        try:
            image = Image.open(io.BytesIO(contents))
            # Verify it's actually an image
            image.verify()
            # Reopen after verify (verify closes the file)
            image = Image.open(io.BytesIO(contents)).convert('RGB')
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image file: {str(e)}"
            )
        
        # Validate image dimensions (max 5000x5000)
        max_dimension = 5000
        if image.width > max_dimension or image.height > max_dimension:
            # Resize if too large
            ratio = min(max_dimension / image.width, max_dimension / image.height)
            new_size = (int(image.width * ratio), int(image.height * ratio))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        
        # Preprocess (image is already a PIL Image)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = class_names[predicted.item()]
        confidence_score = confidence.item()
        
        # Get all class probabilities
        probs_dict = {
            class_names[i]: float(probabilities[0][i].item())
            for i in range(len(class_names))
        }
        
        return {
            "predicted_class": predicted_class,
            "confidence": confidence_score,
            "probabilities": probs_dict,
            "image_size": image.size,
            "original_filename": file.filename
        }
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

