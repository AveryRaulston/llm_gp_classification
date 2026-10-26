```python
import sys

def feature_extractor(record):
    """
    Extract features from the given data record.
    
    Args:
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
    Classify a data record based on the provided features and rules.
    
    Args:
        x (dict): The data record to classify.
        
    Returns:
        int: 0 or 1, representing the class label.
    """
    # Helper function to extract features
    features = feature_extractor(x)
    
    # Example classification logic using thresholds and rules
    if features[0] == "no checking":
        return 1
    
    if features[2] == "all paid":
        return 1
    
    return 0
```