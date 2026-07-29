import streamlit as st
import joblib
import pandas as pd

#load and save model & encoders
model = joblib.load("model/injury_risk_model.pk1")

st.sidebar.title("🏃 InjuryIQ ")
st.sidebar.markdown("""---""")
st.sidebar.subheader("📌 About")
st.sidebar.info( "This system predicts an athlete's injury risk using Machine Learning.")
st.sidebar.markdown("---")
st.sidebar.subheader("👩‍💻 Developer")
st.sidebar.write("**Yogita Lahare**")
st.sidebar.markdown("---")
st.sidebar.subheader("💡 • Predict • Prevent • Perform ")


injury_encoder = joblib.load("model/injury_encoder.pk1")
fatigue_encoder = joblib.load("model/fatigue_encoder.pk1")
risk_encoder = joblib.load("model/risk_encoder.pk1")

col1, col2, col3 = st.columns([2,1,2])

with col2:
  st.image("images/logo.png",use_container_width=True)
#creating the page title
st.title("🏃 InjuryIQ")
st.caption("Athlete Injury Risk Predictor")

st.write("Enter the athletes details below to predict injury risk.")

#creating input fields
age = st.number_input("Age",
                      min_value=10,
                      max_value=40,
                      value=18)
bmi = st.number_input("BMI",
                      min_value=10.0,
                      max_value=40.0,
                      value=22.0)
sleep = st.slider("Sleep Hours",
                  3,
                  12,
                  7)
training = st.slider("Training Hours",
                     1,
                     6,
                     2)
warmup = st.slider("Warm-up Minutes",
                   0,
                   30,
                   10)
hydration = st.slider("Hydration (Litres)",
                      1.0,
                      5.0,
                      2.5)
previous_injury = st.selectbox("Previous Injury",
                               ["No","Yes"])
fatigue = st.selectbox("Fatigue Level",
                       ["Low","Medium","High"])

#Athlete Details
st.subheader("👤 Athlete Details")

st.write(f"**Age:** {age} years")
st.write(f"**BMI:** {bmi}")
st.write(f"**Sleep Hours:** {sleep}")
st.write(f"**Training Hours:** {training}")
st.write(f"**Warm-up:** {warmup} minutes")
st.write(f"**Hydration:** {hydration} litres")
st.write(f"**Previous Injury:** {previous_injury}")
st.write(f"**Fatigue Level:** {fatigue}")

#Predict Button
if st.button("**Predict Injury Risk**"):

    # Encode categorical inputs
    previous_injury_encoded = injury_encoder.transform([previous_injury])[0]
    fatigue_encoded = fatigue_encoder.transform([fatigue])[0]

    #Creat input Dataframe
    input_data = pd.DataFrame({
        "Age":[age],
        "BMI":[bmi],
        "Sleep_Hours":[sleep],
        "Training_Hours":[training],
        "Warmup_Minutes":[warmup],
        "Hydration_Litres":[hydration],
        "Previous_Injury":[previous_injury_encoded],
        "Fatigue_Level":[fatigue_encoded]
    })

    #Add the input summary here
    summary = pd.DataFrame({
      "Feature": [
        "Age",
        "BMI",
        "Sleep Hours",
        "Training Hours",
        "Warm-up Minutes",
        "Hydration",
        "Previous Injury",
        "Fatigue"
    ],
      "Value": [
        age,
        bmi,
        sleep,
        training,
        warmup,
        hydration,
        previous_injury,
        fatigue
    ]
    })

    st.subheader("📊 Input Summary")
    st.table(summary)

    chart_data = pd.DataFrame({
    "Value": [bmi, sleep, training, warmup, hydration]
    }, index=[
    "BMI",
    "Sleep",
    "Training",
    "Warm-up",
    "Hydration"
    ])

    st.subheader("📊 Athlete Metrics")
    st.bar_chart(chart_data)

    #Predict
    prediction = model.predict(input_data)

    # Predict the class
    prediction = model.predict(input_data)

    # Get prediction probabilities
    probabilities = model.predict_proba(input_data)

    # Convert prediction back to text
    result = risk_encoder.inverse_transform(prediction)[0]

    # Risk Score based on model confidence
    risk_score = round(max(probabilities[0]) * 100)

    st.metric("🎯 Model Confidence", f"{risk_score}%")


    if risk_score >= 90:
       st.success("🟢 Very High Confidence")
    elif risk_score >= 75:
       st.info("🔵 High Confidence")
    elif risk_score >= 60:
       st.warning("🟡 Moderate Confidence")
    else:
       st.error("🔴 Low Confidence")

    #Display result
    st.subheader("🗒️ Prediction Result")

    if result == "Low":
        st.success("🟢 Low Injury Risk")
        st.info("""
        ✅ Recommendations:
        - Continue your current training paln.
        - Stay hydrated.
        - Sleep at least 7-8 hours.
        - Warm up before every workout.
        """)

    elif result == "Medium":
        st.warning("🟡 Medium Injury Risk ")
        st.info("""
                ⚠️ Recommendations:
                - Reduce training intensity for few days.
                - Increase hydration.
                - Improve sleep quality.
                - Spend more time warming up.
                """)

    else:
        st.error("🔴 High Injury Risk")
        st.info("""
                🚨 Recommendations:
                - Take adequate rest.
                - Consult a coach or physiotherapist if needed.
                - Reduce training load.
                - Focus on recovery before intense workouts.
                """)

    # Create report
    report = f"""
    INJURY RISK PREDICTION REPORT
    ------------------------------------

    Athlete Details

    Age: {age} years
    BMI: {bmi}
    Sleep Hours: {sleep}
    Training Hours: {training}
    Warm-up Minutes: {warmup}
    Hydration: {hydration} litres
    Previous Injury: {previous_injury}
    Fatigue Level: {fatigue}

    Prediction Result

    Risk Level: {result}
    Model Confidence: {risk_score}%

    Thank you for using InjuryIQ.
    """

   # Download button
    st.download_button(
    label="📥 Download Prediction Report",
    data=report,
    file_name="Athlete_Injury_Risk_Report.txt",
    mime="text/plain"
    )
st.subheader("💪 Daily Fitness Tips")

st.info("""
• Drink 2.5–3 litres of water daily.

• Sleep for 7–9 hours.

• Warm up before every workout.

• Stretch after training.

• Take at least one recovery day every week.
""")       

st.markdown("---")
st.caption("Athlete Injury Risk Predictor | Developed using Python, Streamlit and Machine Learning")       