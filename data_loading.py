import pandas as pd

def load_data():
    url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
    data = pd.read_csv(url)
    
    for col in ["sex", "smoker", "region"]:
        data[col] = data[col].astype('category')
    
    return data


