```python
import sys

def feature_extractor(record):
    """
    Extract features from the given record.
    
    Parameters:
    record (dict): The data record to extract features from.
    
    Returns:
    list: A list of extracted features, each as a float or str.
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
    Classify the given record using the extracted features.
    
    Parameters:
    x (dict): The data record to classify.
    
    Returns:
    int: 0 or 1 representing the class label.
    """
    # Extract features
    features = feature_extractor(x)
    
    # Apply thresholds and rules
    if features[0] == "<0":
        return 1
    elif features[0] <= 200:
        return 0
    elif features[0] >= 200:
        return 1
    
    return 0
```