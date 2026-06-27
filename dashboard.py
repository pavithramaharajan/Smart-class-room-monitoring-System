import streamlit as st
import pandas as pd
import os

st.set_page_config(page_title="Smart Classroom Dashboard", layout="wide")

st.title("🎓 Smart Classroom Student Attention Monitoring Dashboard")

# -----------------------------
# Attendance Data
# -----------------------------
if os.path.exists("attendance.csv"):
    attendance_df = pd.read_csv(
        "attendance.csv",
        names=["Student Name", "Time", "Status"]
    )
else:
    attendance_df = pd.DataFrame(
        columns=["Student Name", "Time", "Status"]
    )

# -----------------------------
# Student Stats Data
# -----------------------------
if os.path.exists("student_stats.csv"):
    stats_df = pd.read_csv("student_stats.csv")
else:
    stats_df = pd.DataFrame(
        columns=[
            "Student Name",
            "Attendance",
            "Distracted Count",
            "Sleep Count",
            "Total Sleep Seconds"
        ]
    )

# -----------------------------
# Metrics Section
# -----------------------------
# Attendance Table
# -----------------------------
st.subheader("📋 Attendance Records")
st.dataframe(attendance_df, use_container_width=True)

# -----------------------------
# Student Behavior Table
# -----------------------------
st.subheader("🧠 Student Behavior Analytics")
st.dataframe(stats_df, use_container_width=True)