import requests

s = requests.Session()

# Register (ignore if already exists)
r = s.post('http://localhost:5000/api/register', json={'username': 'testbot', 'password': 'pass123'})
print('Register:', r.status_code, r.text[:80])

# Login
r = s.post('http://localhost:5000/api/login', json={'username': 'testbot', 'password': 'pass123'})
print('Login:   ', r.status_code, r.text[:80])

# Predict for today: April 6, 2026
r = s.post('http://localhost:5000/api/predict', json={'year': 2026, 'month': 4, 'day': 6})
print('Predict: ', r.status_code)

if r.ok:
    data = r.json()
    print('Model type   :', data.get('model_type', 'unknown'))
    print('Data end date:', data.get('data_end_date', 'unknown'))
    print()
    print('{:<30} {:>14} {:>14}'.format('Target', 'RF Regressor', 'GB Boosting'))
    print('-' * 60)
    for t, rf, gb in zip(data['targets'], data['rf_predictions'], data['log_predictions']):
        print('{:<30} {:>14.4f} {:>14.4f}'.format(t, rf, gb))
else:
    print('Error:', r.text)
