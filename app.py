from flask import Flask, request, jsonify, send_file, render_template
import io
import torch
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
import base64


from requirements import Generator, ResidualBlock

app = Flask(__name__)

# configuracion
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
size = 256

# cargar el modelo
def load_model():
    try:
        model = Generator(3, 3)

        # cargar el checkpoint completo
        checkpoint = torch.load('cyclegan_model.pth', map_location=device)
        
        # extraer solo los pesos del generador A2B
        model.load_state_dict(checkpoint['netG_B2A_state_dict'])

        model.to(device)
        model.eval()
        print("modelo cargado exitosamente")
        return model
    except Exception as e:
        print(f"error cargando el modelo: {e}")
        return None

# cargar el modelo al iniciar
print("cargando el modelo...")
model = load_model()
print("modelo cargado exitosamente")

# transformaciones
transform = transforms.Compose([
    transforms.Resize(size),
    transforms.CenterCrop(size),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def denorm(tensor):
    return (tensor + 1) / 2

@app.route('/')
def index():
    return render_template('camera.html')

@app.route('/convert', methods=['POST'])
def convert_image():
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # decodificar imagen base64
        image_data = data['image'].split(',')[1] # remover el prefijo data:image/jpeg;base64
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

        # preprocesar
        input_tensor = transform(image).unsqueeze(0).to(device)

        # inferencia
        with torch.no_grad():
            output_tensor = model(input_tensor)

        # postprocesar
        output_tensor = denorm(output_tensor.squeeze(0).cpu())
        output_tensor = torch.clamp(output_tensor, 0, 1)
        array = (output_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        result_image = Image.fromarray(array)

        # convertir a base64 para enviar
        img_io = io.BytesIO()
        result_image.save(img_io, 'JPEG', quality=95)
        img_io.seek(0)
        result_base64 = base64.b64encode(img_io.getvalue()).decode('utf-8')

        return jsonify({
            'success': True,
            'image': f'data:image/jpeg;base64,{result_base64}'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
@app.route('/convert_file', methods=['POST'])
def convert_image_file():
    """enpoint alternativo para archivos"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        image = Image.open(file.stream).convert('RGB')

        # preprocesar
        input_tensor = transform(image).unsqueeze(0).to(device)

        #inferencia
        with torch.no_grad():
            output_tensor = model(input_tensor)

        # postprocesar
        output_tensor = denorm(output_tensor.squeeze(0).cpu())
        output_tensor = torch.clamp(output_tensor, 0, 1)
        array = (output_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        result_image = Image.fromarray(array)

        # devolver imagen
        img_io = io.BytesIO()
        result_image.save(img_io, 'JPEG', quality=95)
        img_io.seek(0)

        return send_file(img_io, mimetype='image/jpeg')
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)