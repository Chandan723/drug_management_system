def get_medicine_details(medicine_name):
    """
    Returns dictionary with Price and Alternative (Cheaper) Medicine.
    Mock Database.
    """
    db = {
        'Paracetamol': {'Price': '₹20.00', 'Alternative': 'Generic Para (₹8.00)'},
        'Amoxicillin': {'Price': '₹85.00', 'Alternative': 'Mox-500 (₹45.00)'},
        'Ibuprofen': {'Price': '₹30.00', 'Alternative': 'Brufen Generic (₹12.00)'},
        'Ciprofloxacin': {'Price': '₹110.00', 'Alternative': 'Cip-Gen (₹60.00)'},
        'Metformin': {'Price': '₹45.00', 'Alternative': 'Met-SR (₹22.00)'},
        'Aspirin': {'Price': '₹15.00', 'Alternative': 'Eco-Sprin (₹6.00)'},
        'Cetirizine': {'Price': '₹35.00', 'Alternative': 'Cetzine (₹18.00)'},
        'Antacid': {'Price': '₹90.00', 'Alternative': 'Gas-O-Fast (₹40.00)'},
        'Amlodipine': {'Price': '₹55.00', 'Alternative': 'Amlo-5 (₹25.00)'},
        'Sumatriptan': {'Price': '₹300.00', 'Alternative': 'Suminat (₹120.00)'},
        'Dolo': {'Price': '₹30.00', 'Alternative': 'Para-650 (₹15.00)'},
        'Azithromycin': {'Price': '₹120.00', 'Alternative': 'Azi-Gen (₹70.00)'},
        'Pantoprazole': {'Price': '₹110.00', 'Alternative': 'Pan-40 (₹50.00)'}
    }
    
    return db.get(medicine_name, {'Price': '₹50.00', 'Alternative': 'Generic Equivalent (₹25.00)'})

def get_treatment_for_condition(condition):
    mapping = {
        'Flu': 'Paracetamol',
        'Migraine': 'Sumatriptan',
        'Gastritis': 'Antacid',
        'Hypertension': 'Amlodipine',
        'Allergy': 'Cetirizine',
        'Infection': 'Amoxicillin'
    }
    return mapping.get(condition, 'Paracetamol')

def search_medicines(query):
    """
    Search for medicines by Name OR Symptom.
    """
    query = query.lower()
    results = []
    
    # 1. Symptom Map (Expanded)
    symptom_map = {
        'headache': ['Paracetamol', 'Ibuprofen', 'Aspirin', 'Dolo'],
        'fever': ['Paracetamol', 'Ibuprofen', 'Dolo'],
        'stomach': ['Antacid', 'Pantoprazole', 'Omeprazole'],
        'pain': ['Ibuprofen', 'Aspirin', 'Paracetamol'],
        'allergy': ['Cetirizine'],
        'cold': ['Cetirizine', 'Paracetamol'],
        'bp': ['Amlodipine', 'Losartan'],
        'pressure': ['Amlodipine', 'Losartan'],
        'sugar': ['Metformin'],
        'diabetes': ['Metformin'],
        'cough': ['Azithromycin', 'Amoxicillin'],
        'infection': ['Amoxicillin', 'Azithromycin'],
        'acidity': ['Antacid', 'Pantoprazole'],
        'gas': ['Antacid', 'Pantoprazole']
    }
    
    # Check exact match first
    if query in symptom_map:
        results.extend(symptom_map[query])
    else:
        # Partial match
        for s, meds in symptom_map.items():
            if s in query or query in s:
                results.extend(meds)
            
    # 2. Medicine Name Search
    db_keys = [
        'Paracetamol', 'Amoxicillin', 'Ibuprofen', 'Ciprofloxacin', 
        'Metformin', 'Aspirin', 'Cetirizine', 'Antacid', 
        'Amlodipine', 'Sumatriptan', 'Dolo', 'Azithromycin', 'Pantoprazole'
    ]
    for key in db_keys:
        if query in key.lower() or key.lower() in query:
            results.append(key)
            
    return list(set(results))

def get_home_care(term):
    """
    Returns home care advice based on symptom/medicine.
    """
    term = term.lower()
    advice = {
        'fever': "hydration, rest, cool compress",
        'headache': "dim lights, rest, hydration",
        'cold': "steam inhalation, warm fluids, gargling",
        'cough': "honey & ginger tea, hydration",
        'stomach': "avoid spicy food, eat light (BRAT diet)",
        'pain': "ice/heat pack, rest affected area",
        'flu': "strict bed rest, isolation, fluids",
        'migraine': "dark quiet room, caffeine may help",
        'acidity': "cold milk, upright posture after eating",
        'gas': "walk, warm water",
        'diabetes': "monitor sugar, walking, low carb diet",
        'bp': "low salt, stress management, yoga"
    }
    
    # Check for keywords
    for key, val in advice.items():
        if key in term:
            return val
            
    # Default
    return "Rest, Hydration, Balanced Diet"
