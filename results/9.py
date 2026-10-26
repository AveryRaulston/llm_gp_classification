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
    # Extract and compute features
    checking_status = x["checking_status"]
    duration = x["duration"]
    credit_history = x["credit_history"]
    purpose = x["purpose"]
    credit_amount = x["credit_amount"]
    savings_status = x["savings_status"]
    employment = x["employment"]
    installment_commitment = x["installment_commitment"]
    personal_status = x["personal_status"]
    other_parties = x["other_parties"]
    residence_since = x["residence_since"]
    property_magnitude = x["property_magnitude"]
    age = x["age"]
    other_payment_plans = x["other_payment_plans"]
    housing = x["housing"]
    existing_credits = x["existing_credits"]
    job = x["job"]
    num_dependents = x["num_dependents"]
    own_telephone = x["own_telephone"]
    foreign_worker = x["foreign_worker"]

    # Apply thresholds to decide class 0 or 1
    if (checking_status == "<0" and 
        (duration < 4.0 or 
         (credit_history == "no credits/all paid" and 
          (credit_amount < 250.0 or 
           (savings_status == ">=1000" and 
            (employment == "unemployed" or 
             (credit_history == "all paid" and 
              (credit_amount >= 18424.0 or 
               (savings_status == "no known savings"))))
            )))):

        return 1
    else:
        return 0
```