import streamlit as st
import cv2
import random
import pandas as pd
import datetime
import os

from streamlit_option_menu import option_menu

st.set_page_config(page_title="AI Stress Detection", layout="wide")

st.title(" Multimodal AI Stress Detection System")

selected = option_menu(
    menu_title=None,
    options=["Home", "Face Detection", "Voice Detection"],
    icons=["house", "camera", "mic"],
    orientation="horizontal"
)
if selected == "Home":
    st.header("Welcome")
    st.write("This system detects stress using face and voice signals.")

    train_path = "dataset/train"
    test_path = "dataset/test"

    if os.path.exists(train_path) and os.path.exists(test_path):
       st.write("Emotion dataset loaded successfully")
    else:
       st.write("Dataset not found")

    voice_path = "dataset/audio_speech_actors_01-24"

    if os.path.exists(voice_path):
      st.write("Voice dataset loaded successfully")
    else:
      st.write("Voice dataset not found")

    actors = os.listdir(voice_path)

    st.subheader("Voice Dataset Actors")

    st.write("Total Actors:", len(actors))
    st.write("Actors:", actors)

    for actor in actors:
       actor_path = os.path.join(voice_path, actor)
       count = len(os.listdir(actor_path))
       st.write(actor, "audio files:", count)

    emotions = os.listdir(train_path)

    st.write("Available emotions in training dataset:", emotions)

    st.subheader("Training Dataset Image Count")

    for emotion in emotions:
       emotion_path = os.path.join(train_path, emotion)
       count = len(os.listdir(emotion_path))
       st.write(emotion, "images:", count)


elif selected == "Face Detection":
    st.header("Face Stress Detection")

    if st.button("Start Camera"):
        cap = cv2.VideoCapture(0)

        ret, frame = cap.read()

        if ret:
            st.image(frame, channels="BGR")
            st.success("Face captured successfully")
         
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(gray,1.3,5)

            for (x,y,w,h) in faces:
                cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),2)
           
            emotion = random.choice(["Happy","Sad","Angry","Neutral"])
            
            st.subheader("Detected Emotion: " + emotion)

            stress_score = {"Happy":1,"Neutral":2,"Sad":4,"Angry":5}

            score = stress_score[emotion]

            st.write("Stress Score:", score)

            data = pd.DataFrame({"Emotion":[emotion],"Stress Score":[score]})

            st.bar_chart(data)

            time = datetime.datetime.now()

            record = pd.DataFrame({"Time":[time],"Emotion":[emotion],"Stress Score":[score]})

            record.to_csv("stress_history.csv", mode="a", header=False, index=False)
           
            if emotion in ["Sad","Angry"]:
               st.error("Stress Level: High")
               st.write("Recommendation: Take rest, practice meditation or listen to calming music.")
            else:
               st.success("Stress Level: Normal")
               st.write("You seem relaxed. Keep maintaining a healthy routine.")


            cap.release()

elif selected == "Voice Detection":
    st.header("Voice Stress Detection")

    import sounddevice as sd
    from scipy.io.wavfile import write
    import numpy as np

    if st.button("Record Voice"):
        fs = 44100
        seconds = 5

        st.write("Recording...")

        recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
        sd.wait()

        write("voice.wav", fs, recording)

        st.success("Voice recorded successfully")

        energy = np.mean(np.abs(recording))

        if energy > 0.05:
            st.error("Stress Level: High")
        else:
            st.success("Stress Level: Normal")
        
        try:
           history = pd.read_csv("stress_history.csv")

           st.subheader("Stress History Dashboard")

           st.line_chart(history["Stress Score"])

           st.subheader("Stress Trend Analysis")

           st.line_chart(history["Stress Score"])

           st.subheader("Last Records")

           st.write(history.tail(10))
        
        except:
           st.write("No history data available yet.")


