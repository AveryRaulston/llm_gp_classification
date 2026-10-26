```python
import sys

def feature_extractor(record):
    """
    Extracts features from the input dictionary.
    
    Parameters:
    record (dict): A dictionary containing the features and their values.
    
    Returns:
    list: A list of feature values, each corresponding to one feature in the order they appear.
    """
    features = []
    for key, value in record.items():
        features.append(value)
    return features


def main(x):
    """
    Classifies a data record based on the provided features and class labels.
    
    Parameters:
    x (dict): A dictionary mapping feature names to their values.
    
    Returns:
    int: The class label for the classified record (0 or 1).
    """
    # Extract all features
    features = feature_extractor(x)
    
    # Apply rules to classify
    if features[0] == "no checking":
        return 0
    elif features[0] == ">=200":
        return 1
    elif features[1] > 72.0:
        return 1
    elif features[3] == "repairs" or features[5] == "other":
        return 1
    else:
        return 0
```