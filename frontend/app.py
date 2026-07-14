import streamlit as st
import pandas as pd
import pickle

# Declaring the teams

teams = ["Sunrisers Hyderabad",
    "Royal Challengers Bangalore",
    "Delhi Capitals",
    "Mumbai Indians",
    "Chennai Super Kings",
    "Gujarat Titans",
    "Kolkata Knight Riders",
    "Punjab Kings",
    "Rajasthan Royals",
    "Lucknnow Super Giants"]

# declaring the venues

cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
          'Chandigarh', 'Chennai', 'Ahmedabad', 'Dharamsala',
          'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Mohali']



lrPipeline = pickle.load(open('models/lgPipeline.pkl', 'rb'))


st.title('IPL Win Predictor')


col1, col2 = st.columns(2)

with col1:
    battingteam = st.selectbox('Select the batting team', sorted(teams))

with col2:

    bowlingteam = st.selectbox('Select the bowling team', sorted(teams ,reverse=True) )


city = st.selectbox(
    'Select the city where the match is being played', sorted(cities))


target = st.number_input('Target Score' ,min_value=0,step=1 ,value=200)

col3, col4, col5 = st.columns(3)

with col3:
    score = st.number_input('Score' ,step=1,min_value=0 ,value=10)

with col4:
    overs = st.number_input('Overs Completed' ,max_value=20, min_value=0 ,value=1)

with col5:
    wickets = st.number_input('Wickets Fallen', max_value=10,min_value=0,step=1)




if st.button('Predict Probability'):

    if battingteam==bowlingteam:
        st.error("Both Team canot be same")



    else:     

        runs_left = target-score
        balls_left = 120-(overs*6)
        wickets = 10-wickets
        currentrunrate = score/overs
        requiredrunrate = (runs_left*6)/balls_left

        input_df = pd.DataFrame({'batting_team': [battingteam], 'bowling_team': [bowlingteam], 'city': [city], 'runs_left': [runs_left], 'balls_left': [
                                balls_left], 'wickets': [wickets], 'total_runs_x': [target], 'current_run_rate': [currentrunrate], 'Req_run_rate': [requiredrunrate]})

       

        result = lrPipeline.predict_proba(input_df)
        lossprob = result[0][0]
        winprob = result[0][1]


        st.header(battingteam +" Winning Prob"+"- "+str(round(winprob*100))+"%")

        st.header(bowlingteam+" Winning Prob"+"- "+str(round(lossprob*100))+"%")

        
        

        