import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

model = joblib.load(Path(__file__).parent.parent / "models/pipeline.pkl")

def main():

    st.title("ASG 05 MD - Fransiska - Spaceship Titanic Model Deployment")
    st.write("Enter passenger information")

    PassengerId = st.text_input("Passenger ID", "0001_01")

    HomePlanet = st.selectbox("Home Planet", ["Earth", "Europa", "Mars"])
    CryoSleep = st.selectbox("CryoSleep", [True, False])
    Cabin = st.text_input("Cabin (Contoh: B/45/P)", "B/45/P")
    Destination = st.selectbox("Destination", ["TRAPPIST-1e", "PSO J318.5-22", "55 Cancri e"])
    Age = st.number_input("Age", 0, 100, 25)
    VIP = st.selectbox("VIP", [True, False])

    RoomService = st.number_input("RoomService", value=0.0)
    FoodCourt = st.number_input("FoodCourt", value=0.0)
    ShoppingMall = st.number_input("ShoppingMall", value=0.0)
    Spa = st.number_input("Spa", value=0.0)
    VRDeck = st.number_input("VRDeck", value=0.0)

    Name = st.text_input("Name", "John Doe")

    # PREDICT
    if st.button("Predict"):

        features = pd.DataFrame([{
            "PassengerId": PassengerId,
            "HomePlanet": HomePlanet,
            "CryoSleep": CryoSleep,
            "Cabin": Cabin,
            "Destination": Destination,
            "Age": Age,
            "VIP": VIP,
            "RoomService": RoomService,
            "FoodCourt": FoodCourt,
            "ShoppingMall": ShoppingMall,
            "Spa": Spa,
            "VRDeck": VRDeck,
            "Name": Name
        }])

        prediction = model.predict(features)

        if prediction[0]:
            st.success("Passenger will be transported")
        else:
            st.error("Passenger will NOT be transported")


if __name__ == "__main__":
    main()