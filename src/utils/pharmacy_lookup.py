import pandas as pd
import random

def get_nearby_pharmacies(lat=0, lon=0):
    """
    Simulates a geolocation search for nearby pharmacies.
    Returns a DataFrame with Pharmacy Name, Distance, and Delivery Status.
    """
    pharmacies = [
        {"Name": "HealthPlus Pharmacy", "Distance": "0.5 km", "Delivery": "Available (30 mins)"},
        {"Name": "City Care Chemist", "Distance": "1.2 km", "Delivery": "Available (1 hour)"},
        {"Name": "Green Cross Docs", "Distance": "2.1 km", "Delivery": "Pickup Only"},
        {"Name": "Night & Day Meds", "Distance": "0.8 km", "Delivery": "Available (45 mins)"},
        {"Name": "Apollo Pharmacy", "Distance": "1.5 km", "Delivery": "Available (20 mins)"}
    ]
    
    # Shuffle to make it feel dynamic
    random.shuffle(pharmacies)
    return pd.DataFrame(pharmacies)
