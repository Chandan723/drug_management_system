import numpy as np
from PIL import Image

# Global Reader Cache (to prevent reloading model on every click)
reader = None

def get_reader():
    global reader
    try:
        import easyocr
        if reader is None:
            print("Loading EasyOCR Model...")
            reader = easyocr.Reader(['en'], gpu=False) # GPU=False for compatibility
        return reader
    except ImportError:
        return None

import requests
import io
import time
import cv2

def preprocess_image(image_bytes):
    """
    Advanced Image Preprocessing Pipeline for Medical Rx.
    1. Convert to Grayscale
    2. Apply Gaussian Blur (Denoising)
    3. Adaptive Thresholding (Binarization)
    Returns: Processed Image (numpy array)
    """
    try:
        # Convert BytesIO to numpy array
        file_bytes = np.asarray(bytearray(image_bytes.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        # 1. Grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 2. Denoise (Gaussian Blur)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 3. Adaptive Thresholding (Preserves text, removes shadows)
        thresh = cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        
        # Reset pointer for original image usage if needed elsewhere
        image_bytes.seek(0)
        
        return thresh, image
    except Exception as e:
        print(f"Preprocessing Failed: {e}")
        image_bytes.seek(0)
        return None, None

def extract_with_huggingface_api(image_file, api_key=None):
    """
    Uses Hugging Face Inference API for TrOCR (Microsoft).
    Best for Handwriting.
    """
    if not api_key:
        print("No HF API Key provided. Skipping TrOCR.")
        return None
        
    API_URL = "https://api-inference.huggingface.co/models/microsoft/trocr-base-handwritten"
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        print("Sending to Hugging Face TrOCR...")
        image_file.seek(0)
        data = image_file.read()
        
        response = requests.post(API_URL, headers=headers, data=data, timeout=20)
        
        if response.status_code == 200:
            # Result is usually a list of dicts: [{'generated_text': '... '}]
            result = response.json()
            if isinstance(result, list) and 'generated_text' in result[0]:
                text = result[0]['generated_text']
                return text
        else:
            print(f"HF Error {response.status_code}: {response.text}")
            
    except Exception as e:
        print(f"HF TrOCR Failed: {e}")
        return None

def extract_with_ocr_space(image_file, api_key='helloworld', language='eng'):
    # ... existing ...
    return None

def extract_text_from_image(image_file, hf_key=None):
    """
    Priority 1: Hugging Face TrOCR (Best for Handwriting)
    Priority 2: Cloud OCR (OCR.space)
    Priority 3: EasyOCR (Local)
    """
    # 0. Convert BytesIO
    image_bytes = io.BytesIO(image_file.getvalue())
    
    # 1. Try Hugging Face (TrOCR) if Key exists
    if hf_key:
        hf_text = extract_with_huggingface_api(image_bytes, hf_key)
        if hf_text and len(hf_text) > 3:
            return hf_text
            
    # 2. Try OCR.space (Cloud) - Free fallback
    image_bytes.seek(0)
    cloud_text = extract_with_ocr_space(image_bytes)
    if cloud_text and len(cloud_text) > 5:
        return cloud_text

    # 3. Preprocess for Local Engines
    image_bytes.seek(0)
    processed_img, original_img = preprocess_image(image_bytes)
    
    img_to_use = processed_img if processed_img is not None else np.array(Image.open(image_bytes))

    # 4. Try EasyOCR (Local)
    reader_instance = get_reader()
    if reader_instance:
        print("Scanning with EasyOCR (Enhanced)...")
        try:
            # Pass the preprocessed numpy array directly
            result = reader_instance.readtext(img_to_use, detail=0)
            text = " ".join(result)
            if len(text) > 5: return text
        except Exception as e:
            print(f"EasyOCR Failed: {e}")

    # 5. Tesseract
    try:
        import pytesseract
        print("Scanning with Tesseract...")
        # Tesseract works best on the thresholded image
        text = pytesseract.image_to_string(img_to_use)
        if len(text) > 5:
            return text
    except:
        pass

    # 2. Try EasyOCR (Local)
    # ... existing logic ...
    image_bytes.seek(0)
    image = Image.open(image_bytes)
    image_np = np.array(image)
    
    reader_instance = get_reader()
    if reader_instance:
        print("Scanning with EasyOCR...")
        try:
            result = reader_instance.readtext(image_np, detail=0)
            text = " ".join(result)
            if len(text) > 5: return text
        except Exception as e:
            print(f"EasyOCR Failed: {e}")

    # 3. Tesseract ...
    # ... (rest of function)
    try:
        import pytesseract
        print("Scanning with Tesseract...")
        text = pytesseract.image_to_string(image)
        if len(text) > 5:
            return text
    except:
        pass

    # 3. Last Resort: Simulation
    return "SIMULATION_MODE: Could not load robust OCR engine.\n" + simulate_ocr_result()

def simulate_ocr_result():
    return """
    CLINIC PRESCRIPTION
    Patient Name: Demo Patient
    Rx:
    1. Paracetamol 500mg
    2. Amoxicillin 250mg
    3. Metformin 500mg (SR)
    4. Cetirizine 10mg
    """

def extract_medicines_from_text(text):
    import difflib
    
    known_drugs = [
        'Paracetamol', 'Amoxicillin', 'Ibuprofen', 'Ciprofloxacin', 
        'Metformin', 'Aspirin', 'Cetirizine', 'Antacid', 
        'Amlodipine', 'Sumatriptan', 'Azithromycin', 'Pantoprazole',
        'Atorvastatin', 'Omeprazole', 'Losartan', 'Gabapentin'
    ]
    
    found_drugs = []
    # Improved tokenizer for messy OCR output
    # Replace common OCR noise chars
    clean_text = text.replace('|', ' ').replace('\n', ' ').replace('-', ' ')
    text_words = clean_text.split()
    
    for word in text_words:
        clean_word = ''.join(e for e in word if e.isalnum())
        if len(clean_word) < 4: continue # Skip short noise
        
        matches = difflib.get_close_matches(clean_word, known_drugs, n=1, cutoff=0.75)
        
        if matches:
            match = matches[0]
            if match not in found_drugs:
                found_drugs.append(match)
            
    return found_drugs
