```python
import sys

def feature_extractor(record):
    """
    Extracts features from the input record.
    
    Parameters:
    record (dict): The data record containing all features.
    
    Returns:
    list: A list of extracted features.
    """
    return [
        record["checking_status"],
        record["duration"],
        record["credit_history"],
        record["purpose"],
        record["credit_amount"],
        record["savings_status"],
        record["employment"],
        record["installment_commitment"],
        record["personal_status"],
        record["other_parties"],
        record["residence_since"],
        record["property_magnitude"],
        record["age"],
        record["other_payment_plans"],
        record["housing"],
        record["existing_credits"],
        record["job"],
        record["num_dependents"],
        record["own_telephone"],
        record["foreign_worker"]
    ]
```

def main(x):
    """
    Classifies the input record using helper functions.
    
    Parameters:
    x (dict): The data record to classify.
    
    Returns:
    int: The class label for the record (0 or 1).
    """
    # Extract all features and compute a weighted score
    score = 0.0
    
    for feature, value in zip(feature_extractor(x), [0.5]*len(feature_extractor(x))):
        if isinstance(value, str) and "checking" in feature:
            score += 0.2 * (value == "no checking")
        elif isinstance(value, float) and value >= 72.0:
            score += 0.3 * (value > 4.0)
        else:
            score += 0.1
        
    return 1 if score > 0.3 else 0
```