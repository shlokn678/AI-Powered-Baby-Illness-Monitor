import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from flask import Flask, request, jsonify
from PIL import Image
import numpy as np
import io
import json
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# Model was trained with 3 classes but we only show 2
FULL_LABELS = ["jaundice", "normal", "rash"]  # Original order from training
DISPLAY_LABELS = ["jaundice", "rash"]  # Only these will be shown
model = None

def load_model_safe():
    global model
    
    # Load SavedModel with signature
    model_path = 'baby_image_model'
    if os.path.exists(model_path):
        try:
            print(f"\nLoading SavedModel from: {model_path}")
            import tensorflow as tf
            
            # Load as TensorFlow SavedModel (not Keras)
            loaded = tf.saved_model.load(model_path)
            
            # Get the serving function
            model = loaded.signatures['serving_default']
            
            print("✅ MODEL LOADED SUCCESSFULLY!")
            print(f"   Classifying: {' vs '.join(DISPLAY_LABELS)}\n")
            return True
        except Exception as e:
            print(f"❌ Error loading SavedModel: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print(f"❌ SavedModel folder not found: {model_path}")
        return False

success = load_model_safe()

@app.route('/')
def index():
    try:
        return open('index.html').read()
    except:
        status = "✅ READY" if model else "❌ NOT LOADED"
        return f"""
        <html>
            <body style="font-family: Arial; padding: 50px; text-align: center; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; min-height: 100vh;">
                <div style="background: white; color: #333; padding: 40px; border-radius: 20px; max-width: 600px; margin: 0 auto;">
                    <h1>👶 Baby Image Classifier</h1>
                    <h2>{status}</h2>
                    <p>Diagnosis: {' or '.join(DISPLAY_LABELS).upper()}</p>
                </div>
            </body>
        </html>
        """

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        print("Received prediction request...")
        
        file = request.files['image']
        img = Image.open(io.BytesIO(file.read()))
        img = img.convert('RGB').resize((224, 224))
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.expand_dims(img_array, 0)
        
        print("Running prediction...")
        
        # Call SavedModel serving signature
        import tensorflow as tf
        output = model(tf.constant(img_array))
        
        # Get output tensor
        output_key = list(output.keys())[0]
        preds = output[output_key].numpy()[0]
        
        # Extract only jaundice and rash probabilities
        jaundice_prob = float(preds[0])  # index 0
        normal_prob = float(preds[1])    # index 1 (ignored)
        rash_prob = float(preds[2])      # index 2
        
        # Compare only jaundice vs rash
        if jaundice_prob > rash_prob:
            label = "jaundice"
            confidence = jaundice_prob
        else:
            label = "rash"
            confidence = rash_prob
        
        result = {
            'label': label,
            'confidence': confidence,
            'all_probs': {
                'jaundice': jaundice_prob,
                'rash': rash_prob
            }
        }
        
        print(f"Result: {result}")
        response = jsonify(result)
        response.headers.add('Access-Control-Allow-Origin', '*')
        return response
        
    except Exception as e:
        print(f"❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    if model:
        print("✅ MODEL LOADED - http://localhost:5000")
        print(f"   Diagnosis options: {' or '.join(DISPLAY_LABELS).upper()}")
    else:
        print("❌ MODEL NOT LOADED")
    print("="*60 + "\n")
    
    app.run(debug=True, port=5000, use_reloader=False)
