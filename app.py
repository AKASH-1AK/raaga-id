from flask import Flask, render_template, request, jsonify
import os
import numpy as np
import torch
import torch.nn as nn
import librosa
from werkzeug.utils import secure_filename

# -----------------------
# Configuration & Constants
# -----------------------
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB
app.config['ALLOWED_EXTENSIONS'] = {'wav', 'mp3', 'flac', 'ogg', 'm4a'}
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MODEL_PATH = 'models/raga_lstm.pth'
LABEL_ENCODER_PATH = 'models/label_encoder_classes.npy'

# Model Hyperparameters
HIDDEN_DIM = 128
MAX_LEN = 256      # Max frames per sequence expected by the LSTM (Time dimension)

# Librosa Feature Extraction Constants (Standard values for consistent framing)
SAMPLE_RATE = 22050
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512 # The number of samples between successive frames

# -----------------------
# LSTM Model Definition
# -----------------------
class RagaLSTMClassifier(nn.Module):
    """Defines the Bidirectional LSTM model architecture."""
    def __init__(self, input_dim, hidden_dim, num_classes, num_layers=2, dropout=0.3):
        super().__init__()
        # Bidirectional LSTM
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout, bidirectional=True)
        # Output layer (2 * hidden_dim for bidirectional)
        self.fc = nn.Linear(hidden_dim*2, num_classes)

    def forward(self, x):
        # x shape: (batch_size/num_chunks, seq_len/MAX_LEN, input_dim)
        # hn is the hidden state for the last time step
        _, (hn, _) = self.lstm(x)
        
        # Concatenate the final hidden states of the forward (hn[-2]) and backward (hn[-1]) LSTMs
        out = torch.cat((hn[-2], hn[-1]), dim=1)
        return self.fc(out)

# -----------------------
# Feature Extraction Helper Functions
# -----------------------

def allowed_file(filename):
    """Checks if the uploaded file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def extract_all_features(y, sr):
    """
    Extracts various features from the entire audio signal, ensuring frame consistency 
    and compatibility with older Librosa versions.
    """
    
    # 1. Pre-calculate the Spectrogram (S) using the specified window parameters
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    
    # 2. Extract Features using the standard Librosa parameters
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH).T
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH).T
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH).T
    
    # Chroma is calculated from the pre-calculated Spectrogram (S) for cross-version compatibility.
    chroma = librosa.feature.chroma_stft(S=S, sr=sr).T
    
    # Tonnetz uses the harmonic component and requires hop_length
    tonnetz = librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr, hop_length=HOP_LENGTH).T 

    # 3. Synchronize Frame Counts (Crucial: all features must have the same length)
    feature_list = [mfccs, chroma, mel, contrast, tonnetz]
    min_frames = min(f.shape[0] for f in feature_list)
    
    # Truncate all arrays to the minimum frame count
    truncated_features = [f[:min_frames, :] for f in feature_list]
    
    # 4. Stack Features horizontally: (total_frames, feature_dimension)
    return np.hstack(truncated_features)


def create_sequences(file_path, max_len=MAX_LEN):
    """
    Loads audio, extracts all features, and splits the large feature matrix
    into fixed-size sequences (MAX_LEN) for the LSTM model.
    """
    # Load audio using the fixed sample rate
    y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    
    # Extract all features 
    full_feature_matrix = extract_all_features(y, sr)
    total_frames = full_feature_matrix.shape[0]
    sequences = []

    # Iterate through the feature matrix and create fixed-size sequences (non-overlapping windows)
    for start in range(0, total_frames, max_len):
        end = start + max_len
        feat_chunk = full_feature_matrix[start:end, :]

        if feat_chunk.shape[0] < max_len:
            # Pad the last chunk if it's too short, but ignore empty chunks
            if feat_chunk.shape[0] > 0:
                pad_width = max_len - feat_chunk.shape[0]
                feat_chunk = np.pad(feat_chunk, ((0, pad_width), (0, 0)), mode='constant')
            else:
                continue 

        sequences.append(feat_chunk)

    if not sequences:
        raise ValueError("Could not extract any feature sequences from the audio file. It might be too short.")

    # Combine sequences along batch dimension: (num_chunks, max_len, feat_dim)
    return np.stack(sequences, axis=0).astype(np.float32)

# -----------------------
# Prediction Logic
# -----------------------
def predict_raga(file_path):
    """Loads model, extracts features, and performs prediction."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # Load label classes
        le_classes = np.load(LABEL_ENCODER_PATH, allow_pickle=True)
        
        # 1. Extract and sequence features
        features = create_sequences(file_path)
        features = torch.tensor(features).to(device)

        # 2. Initialize and Load Model
        input_dim = features.shape[2] # Feature dimension determined dynamically from extracted data
        model = RagaLSTMClassifier(input_dim, HIDDEN_DIM, len(le_classes)).to(device)
        
        # FIX: Added weights_only=True to suppress the PyTorch FutureWarning
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
        model.eval()

        # 3. Predict
        with torch.no_grad():
            outputs = model(features)  # (num_chunks, num_classes)
            probs = torch.softmax(outputs, dim=1)
            
            # Aggregate predictions across all chunks by averaging probabilities
            avg_probs = probs.mean(dim=0)
            
            pred_idx = torch.argmax(avg_probs).item()
            confidence = avg_probs[pred_idx].item()

        return le_classes[pred_idx], confidence

    except Exception as e:
        # Log error for debugging
        print(f"Prediction Error: {e}")
        return None, str(e)

# -----------------------
# Flask Routes
# -----------------------
@app.route('/')
def index():
    """Renders the main HTML page."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handles file upload and triggers the prediction."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file'}), 400

    # Save file securely
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    raga, confidence = None, None
    try:
        raga, confidence = predict_raga(filepath)
    finally:
        # Ensure the uploaded file is always removed
        if os.path.exists(filepath):
            os.remove(filepath)

    if raga is None:
        return jsonify({'error': f'Prediction failed: {confidence}'}), 500

    # Return Raga name and confidence score (as a percentage)
    return jsonify({'raga': str(raga), 'confidence': float(confidence)*100})

# -----------------------
# Run App
# -----------------------
if __name__ == '__main__':
    # Running on 0.0.0.0 makes it accessible on the local network (like your 10.10.66.185 address)
    app.run(debug=True, host='0.0.0.0', port=5000)
