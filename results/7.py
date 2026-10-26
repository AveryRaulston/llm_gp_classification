```python
import json

def feature_extractor(record):
    """
    Extracts features from the given record.
    
    Parameters:
    record (dict): A dictionary containing the features and their values.
    
    Returns:
    list: A list of extracted features, each as a string or float.
    """
    features = []
    for key, value in record.items():
        if key == "checking_status":
            features.append(value)
        elif key == "duration":
            features.append(float(value))
        elif key == "credit_history":
            features.append(value)
        elif key == "purpose":
            features.append(value)
        elif key == "credit_amount":
            features.append(float(value))
        elif key == "savings_status":
            features.append(value)
        elif key == "employment":
            features.append(int(value))
        elif key == "installment_commitment":
            features.append(int(value))
        elif key == "personal_status":
            features.append(value)
        elif key == "other_parties":
            features.append(value)
        elif key == "residence_since":
            features.append(int(value))
        elif key == "property_magnitude":
            features.append(value)
        elif key == "age":
            features.append(float(value))
        elif key == "other_payment_plans":
            features.append(value)
        elif key == "housing":
            features.append(value)
        elif key == "existing_credits":
            features.append(int(value))
        elif key == "job":
            features.append(int(value))
        elif key == "num_dependents":
            features.append(int(value))
        elif key == "own_telephone":
            features.append(value)
        elif key == "foreign_worker":
            features.append(value)
    return features


def main(x):
    """
    Classifies the data record based on the provided features.
    
    Parameters:
    x (dict): A dictionary containing the features and their values.
    
    Returns:
    int: The class label (0 or 1) for the record.
    """
    # Extract features
    features = feature_extractor(x)
    
    # Apply thresholds to determine the class
    threshold_1 = 4.0
    threshold_2 = 72.0
    
    # Check if credit history is all paid
    if "all_paid" in features and features["credit_history"] == "all_paid":
        result = 1
    else:
        result = 0
    
    # If duration is less than 4.0, classify as 0
    if features["duration"] < threshold_1:
        result = 0
    
    # If duration is between 4.0 and 72.0, classify as 1
    elif threshold_1 <= features["duration"] <= threshold_2:
        result = 1
    
    return result
```