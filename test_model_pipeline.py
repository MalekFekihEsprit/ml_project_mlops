import pandas as pd
from model_pipeline import prepare_data

def test_prepare_data():
    # On crée un petit DataFrame de test
    data = {
        'RowNumber': [1, 2, 3],
        'CustomerId': [1001, 1002, 1003],
        'Surname': ['A', 'B', 'C'],
        'CreditScore': [600, 700, 800],
        'Geography': ['France', 'Spain', 'Germany'],
        'Gender': ['Female', 'Male', 'Female'],
        'Age': [30, 40, 50],
        'Tenure': [2, 3, 4],
        'Balance': [1000.0, 2000.0, 3000.0],
        'NumOfProducts': [1, 2, 1],
        'HasCrCard': [1, 0, 1],
        'IsActiveMember': [1, 1, 0],
        'EstimatedSalary': [50000.0, 60000.0, 70000.0],
        'Exited': [0, 1, 0]
    }
    df = pd.DataFrame(data)
    df.to_csv('test_data.csv', index=False)

    # Appel de la fonction à tester
    x_train, x_test, y_train, y_test = prepare_data('test_data.csv')

    # Assertions (vérifications)
    assert len(x_train) > 0
    assert 'Surname' not in x_train.columns
    assert 'Geography' not in x_train.columns
    assert 'Exited' not in x_train.columns

    print("Test unitaire passé avec succès !")
