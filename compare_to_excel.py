import json
import pandas as pd


with open("runs_compare/results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

table = pd.DataFrame(data)
table = table.sort_values(by="map50_95", ascending=False)

table.to_excel("runs_compare/report.xlsx", index=False)

print("Excel отчет сохранен: runs_compare/report.xlsx")
print(table)
