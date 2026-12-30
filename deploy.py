from flask import Flask, render_template, request
import pickle
import traceback

app = Flask(__name__)

# Tarifs par minute (charge = minutes x tarif), tels que dans le jeu de données
RATE_DAY = 0.17
RATE_EVE = 0.085
RATE_NIGHT = 0.045
RATE_INTL = 0.27

# Charger le modèle
with open('savedmodel.sav', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/dashboards')
def dashboards():
    # Données pour les graphiques
    dashboard_data = {
        'customer_health': {
            'title': 'Santé Clients',
            'charts': {
                'churn_risk': {
                    'type': 'doughnut',
                    'data': [32, 68],  # 32% risque, 68% safe
                    'labels': ['À risque', 'Fidèles'],
                    'colors': ['#ff6384', '#36a2eb']
                },
                'satisfaction': {
                    'type': 'bar',
                    'data': [15, 35, 40, 10],  # Très satisfait à très insatisfait
                    'labels': ['Très satisfait', 'Satisfait', 'Neutre', 'Insatisfait'],
                    'colors': ['#4bc0c0', '#4bc0c0', '#ffcd56', '#ff6384']
                }
            }
        },
        'retention': {
            'title': 'Rétention Clients',
            'charts': {
                'monthly_churn': {
                    'type': 'line',
                    'data': [12, 19, 15, 8, 7, 10],
                    'labels': ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Juin'],
                    'colors': '#9966ff'
                },
                'retention_reasons': {
                    'type': 'polarArea',
                    'data': [35, 25, 20, 15, 5],
                    'labels': ['Prix', 'Service', 'Produit', 'Concurrence', 'Autre'],
                    'colors': ['#ff9f40', '#ff6384', '#36a2eb', '#9966ff', '#c9cbcf']
                }
            }
        }
    }
    return render_template('dashboards.html', dashboards=dashboard_data)

@app.route('/retention-tips')
def retention_tips():
    return render_template('retention_tips.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Récupérer les valeurs des champs du formulaire
        Account_length = float(request.form.get('Account_length', 0))
        International_plan = 1 if request.form.get('International_plan', '').lower() == 'yes' else 0
        Voice_mail_plan = 1 if request.form.get('Voice_mail_plan', '').lower() == 'yes' else 0
        Number_vmail_messages = float(request.form.get('Number_vmail_messages', 0))
        Total_day_minutes = float(request.form.get('Total_day_minutes', '0').replace(',', '.'))
        Total_day_calls = float(request.form.get('Total_day_calls', 0))
        Total_eve_minutes = float(request.form.get('Total_eve_minutes', '0').replace(',', '.'))
        Total_eve_calls = float(request.form.get('Total_eve_calls', 0))
        Total_night_minutes = float(request.form.get('Total_night_minutes', '0').replace(',', '.'))
        Total_night_calls = float(request.form.get('Total_night_calls', 0))
        Total_intl_minutes = float(request.form.get('Total_intl_minutes', '0').replace(',', '.'))
        Total_intl_calls = float(request.form.get('Total_intl_calls', 0))
        Customer_service_calls = float(request.form.get('Customer_service_calls', 0))

        # Le modèle a été entraîné sur les charges, pas sur les minutes :
        # on convertit les minutes saisies avec les tarifs du jeu de données.
        Total_day_charge = round(Total_day_minutes * RATE_DAY, 2)
        Total_eve_charge = round(Total_eve_minutes * RATE_EVE, 2)
        Total_night_charge = round(Total_night_minutes * RATE_NIGHT, 2)
        Total_intl_charge = round(Total_intl_minutes * RATE_INTL, 2)

        # Ordre identique à FEATURES dans train_model.py
        features = [[
            Account_length, International_plan, Voice_mail_plan,
            Number_vmail_messages, Total_day_calls, Total_day_charge,
            Total_eve_calls, Total_eve_charge, Total_night_calls,
            Total_night_charge, Total_intl_calls, Total_intl_charge,
            Customer_service_calls
        ]]

        print(f"Features utilisées pour la prédiction : {features}")

        # Effectuer la prédiction
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])
        print(f"Résultat de la prédiction : {prediction} (probabilité de churn : {probability:.2%})")
        return render_template('result.html', result=prediction, probability=round(probability * 100, 1))

    except Exception as e:
        print(f"Erreur lors de la prédiction : {e}")
        traceback.print_exc()
        return f"Une erreur est survenue : {e}<br>{traceback.format_exc()}"
    

if __name__ == '__main__':
    app.run(debug=True)
