"""
Modern Web Interface for Weather Classification
Using Gradio for beautiful, interactive UI
"""
import gradio as gr
import torch
from PIL import Image
import torchvision.transforms as transforms
import sys
from pathlib import Path
import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

sys.path.append(str(Path(__file__).parent))

from models import get_model, get_device

# Global variables
model = None
device = None
class_names = None  # Will be loaded from config
checkpoint_path = "models/best_efficientnet_b0_pretrained.pth"

# Class colors for visualization
class_colors = {
    "cloudy": "#8B9DC3",
    "sunny": "#FFD700",
    "foggy": "#D3D3D3",
    "rainy": "#4169E1",
    "snowy": "#FFFFFF"
}

# Class emojis
class_emojis = {
    "cloudy": "☁️",
    "sunny": "☀️",
    "foggy": "🌫️",
    "rainy": "🌧️",
    "snowy": "❄️"
}


def load_model():
    """Load the trained model"""
    global model, device, class_names
    
    if model is not None:
        return model, device
    
    device = get_device("auto")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint['config']
    
    # Doğru dataset mapping: 0=cloudy, 1=sunny, 2=rainy, 3=snowy, 4=foggy
    # Model'in output index'leri dataset klasör numaralarına karşılık geliyor
    correct_class_names = ["cloudy", "sunny", "rainy", "snowy", "foggy"]
    class_names = correct_class_names
    
    model = get_model(
        model_name=config['model']['name'],
        num_classes=config['model']['num_classes'],
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"✅ Model loaded: {config['model']['name']}")
    print(f"✅ Classes: {class_names}")
    
    return model, device


def preprocess_image(image):
    """Preprocess image for model"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    elif not isinstance(image, Image.Image):
        image = Image.fromarray(image).convert('RGB')
    
    image_tensor = transform(image).unsqueeze(0)
    return image_tensor, image


def predict(image):
    """Predict weather class from image"""
    if image is None:
        return None, None, None
    
    try:
        # Load model if not loaded
        model, device = load_model()
        
        # Preprocess
        image_tensor, original_image = preprocess_image(image)
        image_tensor = image_tensor.to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = class_names[predicted.item()]
        confidence_score = confidence.item()
        
        # Get all probabilities
        probs = probabilities[0].cpu().numpy()
        prob_dict = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
        
        # Create visualization
        fig = create_probability_chart(prob_dict, predicted_class, confidence_score)
        
        # Create result text
        result_text = create_result_text(predicted_class, confidence_score, prob_dict)
        
        return original_image, fig, result_text
    
    except Exception as e:
        return None, None, f"❌ Hata: {str(e)}"


def create_probability_chart(prob_dict, predicted_class, confidence):
    """Create a beautiful probability chart"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    classes = list(prob_dict.keys())
    probs = list(prob_dict.values())
    colors = [class_colors.get(cls, "#808080") for cls in classes]
    
    # Highlight predicted class
    highlight_colors = []
    for cls in classes:
        if cls == predicted_class:
            highlight_colors.append(class_colors[cls])
        else:
            highlight_colors.append("#E0E0E0")
    
    bars = ax.barh(classes, probs, color=highlight_colors, edgecolor='black', linewidth=1.5)
    
    # Add value labels
    for i, (bar, prob) in enumerate(zip(bars, probs)):
        ax.text(prob + 0.01, i, f'{prob:.1%}', 
                va='center', fontsize=12, fontweight='bold')
    
    ax.set_xlim(0, 1)
    ax.set_xlabel('Olasılık', fontsize=12, fontweight='bold')
    ax.set_title(f'🌤️ Hava Durumu Tahminleri - {class_emojis[predicted_class]} {predicted_class.upper()}', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    return fig


def create_result_text(predicted_class, confidence, prob_dict):
    """Create formatted result text"""
    emoji = class_emojis[predicted_class]
    text = f"""
# {emoji} Tahmin: {predicted_class.upper()}

## Güven: {confidence:.1%}

### Tüm Sınıflar:
"""
    # Sort by probability
    sorted_probs = sorted(prob_dict.items(), key=lambda x: x[1], reverse=True)
    
    for cls, prob in sorted_probs:
        emoji = class_emojis[cls]
        bar_length = int(prob * 20)
        bar = "█" * bar_length
        text += f"\n{emoji} **{cls.capitalize()}**: {prob:.1%} {bar}\n"
    
    return text


def create_examples():
    """Create example images section"""
    # Try to find example images from test data
    examples_dir = Path("../Weather-Detection-Using-Images-master/Data")
    examples = []
    
    if examples_dir.exists():
        # Dataset klasörleri: 0=cloudy, 1=sunny, 2=rainy, 3=snowy, 4=foggy
        for class_idx in range(5):
            class_dir = examples_dir / str(class_idx)
            if class_dir.exists():
                images = list(class_dir.glob("*.jpg"))[:2]  # Get 2 examples per class
                # Absolute path kullan
                for img in images:
                    examples.append(str(img.resolve()))
    
    return examples if examples else None


# Custom CSS for modern look
custom_css = """
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
}
.main-header {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    padding: 30px;
    border-radius: 10px;
    margin-bottom: 20px;
}
.prediction-box {
    background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    padding: 20px;
    border-radius: 10px;
    margin: 10px 0;
}
"""


def create_interface():
    """Create Gradio interface"""
    # Try new Gradio API first, fallback to old
    try:
        demo = gr.Blocks()
    except:
        demo = gr.Blocks(css=custom_css, theme=gr.themes.Soft())
    
    with demo:
        # Header
        gr.Markdown("""
        <div class="main-header">
        <h1>🌤️ Hava Durumu Sınıflandırma</h1>
        <p>Görüntüden hava durumunu tahmin eden AI modeli</p>
        <p style="font-size: 14px;">EfficientNet-B0 • 86.31% Accuracy</p>
        </div>
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Görsel Yükle")
                image_input = gr.Image(
                    type="pil",
                    label="Görsel Seçin",
                    height=400
                )
                
                with gr.Row():
                    predict_btn = gr.Button("🔍 Tahmin Et", variant="primary", size="lg")
                    clear_btn = gr.Button("🗑️ Temizle", variant="secondary")
                
                gr.Markdown("""
                ### 📋 Kullanım
                1. Yukarıdan bir görsel yükleyin
                2. "Tahmin Et" butonuna tıklayın
                3. Sonuçları görüntüleyin
                
                **Desteklenen formatlar**: JPG, PNG, JPEG
                """)
            
            with gr.Column(scale=1):
                gr.Markdown("### 📊 Sonuçlar")
                output_image = gr.Image(label="Yüklenen Görsel", height=300)
                output_chart = gr.Plot(label="Olasılık Dağılımı")
                output_text = gr.Markdown(label="Detaylı Sonuçlar")
        
        # Examples section
        examples = create_examples()
        if examples:
            gr.Markdown("### 🖼️ Örnek Görseller")
            # Gradio Examples expects list of lists for each input
            examples_list = [[ex] for ex in examples]
            gr.Examples(
                examples=examples_list,
                inputs=image_input,
                outputs=[output_image, output_chart, output_text],
                fn=predict,
                label="Örnek görselleri deneyin - Tıklayınca otomatik tahmin yapılır",
                cache_examples=False
            )
        
        # Footer
        gr.Markdown("""
        ---
        <div style="text-align: center; color: #666; padding: 20px;">
        <p>Weather Classification Model • EfficientNet-B0</p>
        <p>Accuracy: 86.31% • Trained on FWID Dataset</p>
        </div>
        """)
        
        # Event handlers
        predict_btn.click(
            fn=predict,
            inputs=image_input,
            outputs=[output_image, output_chart, output_text]
        )
        
        clear_btn.click(
            fn=lambda: (None, None, None, None),
            outputs=[image_input, output_image, output_chart, output_text]
        )
        
        # Auto-predict on image upload
        image_input.change(
            fn=predict,
            inputs=image_input,
            outputs=[output_image, output_chart, output_text]
        )
    
    return demo


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Weather Classification Web App")
    parser.add_argument("--port", type=int, default=7860, help="Port number")
    parser.add_argument("--share", action="store_true", help="Create public URL")
    args = parser.parse_args()
    
    # Load model on startup
    print("🌤️  Hava Durumu Sınıflandırma Web Arayüzü")
    print("=" * 50)
    print("Loading model...")
    try:
        load_model()
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Make sure model file exists: models/best_efficientnet_b0_pretrained.pth")
        sys.exit(1)
    
    print("Starting web interface...")
    print(f"🌐 Server will be available at: http://localhost:{args.port}")
    if args.share:
        print("🔗 Creating public URL...")
    print("=" * 50)
    
    # Create and launch interface
    demo = create_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        show_error=True,
        css=custom_css,
        theme=gr.themes.Soft()
    )

