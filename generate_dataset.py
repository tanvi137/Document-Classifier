
import pandas as pd
import random
from pathlib import Path

random.seed(42)

categories={
"Sports":{"subjects":["The cricket team","The football club","The tennis player","The athlete","The coach","The captain","The batsman","The bowler","The referee","The stadium"],
"verbs":["won","lost","dominated","celebrated","prepared for","qualified for","finished","started","completed","organized"],
"objects":["the championship","the tournament","the final","the match","the league","training camp","the season","the world cup","the series","the event"]},
"Technology":{"subjects":["Python","Artificial Intelligence","The software","The application","The developer","The cloud platform","The database","The smartphone","The laptop","The company"],
"verbs":["improved","supports","uses","developed","launched","optimized","secured","stores","processes","analyzes"],
"objects":["machine learning","data analysis","cloud computing","cybersecurity","web development","automation","large datasets","user authentication","API integration","system performance"]},
"Politics":{"subjects":["The government","The parliament","The minister","The president","The cabinet","The election commission","The mayor","The chief minister","The senate","The opposition"],
"verbs":["announced","approved","debated","introduced","discussed","rejected","supported","implemented","reviewed","presented"],
"objects":["a new policy","the education bill","economic reforms","the budget","public welfare schemes","new regulations","tax reforms","the proposal","health initiatives","development plans"]},
"Business":{"subjects":["The company","The startup","The CEO","The bank","The investors","The market","The business","The retailer","The manufacturer","The organization"],
"verbs":["reported","increased","reduced","announced","expanded","secured","improved","recorded","launched","achieved"],
"objects":["record profits","new investments","quarterly earnings","market growth","international expansion","customer satisfaction","higher sales","a new product","strong revenue","business growth"]}
}
extras=["this year","during the conference","last week","successfully","with great results","after detailed planning","ahead of schedule","across multiple regions","for the first time","with positive feedback"]
rows=[]
for label,d in categories.items():
    seen=set()
    while len(seen)<300:
        seen.add(f"{random.choice(d['subjects'])} {random.choice(d['verbs'])} {random.choice(d['objects'])} {random.choice(extras)}.")
    for t in seen:
        rows.append({"text":t,"label":label})
random.shuffle(rows)
Path("dataset").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("dataset/data.csv",index=False)
print("Generated",len(rows),"rows")
