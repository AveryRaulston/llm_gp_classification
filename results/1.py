```python
import re

def feature_extractor(record):
    """
    Extract features from the given record.
    
    Args:
        record (dict): The data record to process.
    
    Returns:
        dict: A new dictionary with extracted features.
    """
    features = {
        'checking_status': record.get('checking_status'),
        'duration': record.get('duration'),
        'credit_history': record.get('credit_history'),
        'purpose': record.get('purpose'),
        'credit_amount': record.get('credit_amount'),
        'savings_status': record.get('savings_status'),
        'employment': record.get('employment'),
        'installment_commitment': record.get('installment_commitment'),
        'personal_status': record.get('personal_status'),
        'other_parties': record.get('other_parties'),
        'residence_since': record.get('residence_since'),
        'property_magnitude': record.get('property_magnitude'),
        'age': record.get('age'),
        'other_payment_plans': record.get('other_payment_plans'),
        'housing': record.get('housing'),
        'existing_credits': record.get('existing_credits'),
        'job': record.get('job'),
        'num_dependents': record.get('num_dependents'),
        'own_telephone': record.get('own_telephone'),
        'foreign_worker': record.get('foreign_worker')
    }
    return features


def main(x):
    """
    Classify a data record based on predefined rules and thresholds.
    
    Args:
        x (dict): The data record to classify.
        
    Returns:
        int: 0 or 1, representing the class label.
    """
    # Feature extraction
    features = feature_extractor(x)
    
    # Apply rules
    if features['checking_status'] == '<0':
        return 1
    elif features['checking_status'] == '0<=X<200':
        return 0
    elif features['checking_status'] == '>200':
        return 1
    else:
        return 0
```