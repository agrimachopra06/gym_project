
import streamlit as st
import joblib

# Load models
calorie_model = joblib.load('gym_project/models/calorie_model.pkl')
goal_model = joblib.load('gym_project/models/goal_model.pkl')
injury_model = joblib.load('gym_project/models/injury_model.pkl')
encoder = joblib.load('gym_project/models/injury_encoder.pkl')

st.title('🏋️ AI Fitness Assistant - gym_project')

st.header('Enter Your Details')

weight = st.number_input('Weight')
protein = st.number_input('Protein Intake')
carbs = st.number_input('Carbs Intake')
fat = st.number_input('Fat Intake')

workout_days = st.number_input('Workout Days per Week')
calorie_intake = st.number_input('Daily Calories')
sleep_hours = st.number_input('Sleep Hours')

intensity = st.slider('Workout Intensity', 1, 10)
fatigue = st.slider('Fatigue Level', 1, 10)
previous_injury = st.selectbox('Previous Injury', [0, 1])

if st.button('Predict'):

    calories = calorie_model.predict([[protein, carbs, fat]])
    days = goal_model.predict([[weight, workout_days, calorie_intake, sleep_hours]])
    risk = injury_model.predict([[intensity, sleep_hours, previous_injury, fatigue]])
    risk_label = encoder.inverse_transform(risk)

    st.subheader('Results')

    st.write('🔥 Estimated Calories:', calories[0])
    st.write('🎯 Days to Goal:', days[0])
    st.write('⚠️ Injury Risk:', risk_label[0])
