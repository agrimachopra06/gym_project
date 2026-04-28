
import joblib

calorie_model = joblib.load('gym_project/models/calorie_model.pkl')
goal_model = joblib.load('gym_project/models/goal_model.pkl')
injury_model = joblib.load('gym_project/models/injury_model.pkl')
encoder = joblib.load('gym_project/models/injury_encoder.pkl')

print('---- AI Fitness Assistant ----')

weight = float(input('Enter weight: '))
protein = float(input('Enter protein: '))
carbs = float(input('Enter carbs: '))
fat = float(input('Enter fat: '))

workout_days = float(input('Workout days: '))
calorie_intake = float(input('Calories: '))
sleep = float(input('Sleep hours: '))

intensity = float(input('Intensity: '))
fatigue = float(input('Fatigue: '))
injury = float(input('Previous injury (0/1): '))

calories = calorie_model.predict([[protein, carbs, fat]])
print('Calories:', calories[0])

days = goal_model.predict([[weight, workout_days, calorie_intake, sleep]])
print('Days to goal:', days[0])

risk = injury_model.predict([[intensity, sleep, injury, fatigue]])
print('Injury Risk:', encoder.inverse_transform(risk)[0])
