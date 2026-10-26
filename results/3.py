```python
import sys

def feature_extractor(record):
    """
    Extract features from the record.
    
    Parameters:
    record (dict): The input record with feature names and values.
    
    Returns:
    list: A list of extracted features as floats, strings, or integers.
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
    Classify the given data record based on the provided features and rules.
    
    Parameters:
    x (dict): The input data record with feature names and values.
    
    Returns:
    int: The class label (0 or 1) for the record.
    """
    # Convert all feature values to float if possible
    converted_values = {k: v for k, v in x.items()}
    
    # Apply thresholds and rules to determine the class
    if converted_values["checking_status"] == "<0":
        return 1
    elif converted_values["checking_status"] == "0<=X<200":
        return 0
    elif converted_values["checking_status"] == ">200":
        return 1
    else:
        return 0
```