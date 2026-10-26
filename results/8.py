```python
import sys

def feature_extractor(record):
    """
    Extracts features from the input record.
    
    Parameters:
    record (dict): The data record to extract features from.
    
    Returns:
    list: A list of extracted features, each represented as a string.
    """
    features = []
    for key, value in record.items():
        if key == "checking_status":
            features.append("<0")
        elif key == "duration":
            features.append(str(value))
        elif key == "credit_history":
            features.append("no credits/all paid")
        elif key == "purpose":
            features.append("new car")
        elif key == "credit_amount":
            features.append(str(value))
        elif key == "savings_status":
            features.append("<100")
        elif key == "employment":
            features.append("unemployed")
        elif key == "installment_commitment":
            features.append(str(1))
        elif key == "personal_status":
            features.append("male div/sep")
        elif key == "other_parties":
            features.append("none")
        elif key == "residence_since":
            features.append(str(1))
        elif key == "property_magnitude":
            features.append("car")
        elif key == "age":
            features.append(str(value))
        elif key == "other_payment_plans":
            features.append("bank")
        elif key == "housing":
            features.append("rent")
        elif key == "existing_credits":
            features.append(str(1))
        elif key == "job":
            features.append("unemp/unskilled non res")
        elif key == "num_dependents":
            features.append(str(1))
        elif key == "own_telephone":
            features.append("yes")
        elif key == "foreign_worker":
            features.append("yes")
    return features


def main(x):
    """
    Classifies the input record based on its features.
    
    Parameters:
    x (dict): The data record to classify.
    
    Returns:
    int: The class label (0 or 1).
    """
    # Extract features
    features = feature_extractor(x)
    
    # Apply thresholds and combine with original values
    result = [1] if all(v > 0 for v in features) else [0]
    
    return result[0]