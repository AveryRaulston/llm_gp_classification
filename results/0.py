```python
import sys

def feature_extractor(record):
    """Extract features from the record."""
    return {
        "checking_status": record["checking_status"],
        "duration": record["duration"],
        "credit_history": record["credit_history"],
        "purpose": record["purpose"],
        "credit_amount": record["credit_amount"],
        "savings_status": record["savings_status"],
        "employment": record["employment"],
        "installment_commitment": record["installment_commitment"],
        "personal_status": record["personal_status"],
        "other_parties": record["other_parties"],
        "residence_since": record["residence_since"],
        "property_magnitude": record["property_magnitude"],
        "age": record["age"],
        "other_payment_plans": record["other_payment_plans"],
        "housing": record["housing"],
        "existing_credits": record["existing_credits"],
        "job": record["job"],
        "num_dependents": record["num_dependents"],
        "own_telephone": record["own_telephone"],
        "foreign_worker": record["foreign_worker"]
    }

def main(x):
    """Classify the record based on the extracted features."""
    # Extract all features and convert to numerical values if needed
    features = feature_extractor(x)
    
    # Define a list of class labels
    class_labels = ["0", "1"]
    
    # Create a weighted score for classification
    weighted_score = 0.5 * features["checking_status"] + 0.3 * features["credit_history"] + 0.2 * features["purpose"]
    
    # Classify the record based on the weighted score
    if weighted_score < 1:
        return 0
    else:
        return 1
```