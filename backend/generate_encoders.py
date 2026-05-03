import pandas as pd
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
import json

repo_root = Path('d:/PBL SEM 04')
crime_path = repo_root / 'Datasets' / 'crime_dataset_india.csv'
crime_df = pd.read_csv(crime_path)

crime_col_map = {
    'date reported': 'Date Reported', 'Date Reported': 'Date Reported',
    'city': 'City', 'City': 'City',
    'crime description': 'Crime Description', 'Crime Description': 'Crime Description',
    'total_crimes': 'Total_Crimes', 'Total_Crimes': 'Total_Crimes',
}
crime_df = crime_df.rename(columns=lambda c: crime_col_map.get(c, c))

crime_df['Crime_Type'] = crime_df.get('Crime Description', 'unknown').fillna('unknown').astype(str)
if 'City' not in crime_df.columns:
    crime_df['City'] = crime_df.get('District', 'india')
if 'State' not in crime_df.columns:
    crime_df['State'] = crime_df['City']
if 'District' not in crime_df.columns:
    crime_df['District'] = crime_df['City']

# clean_locations
for col in ('State', 'District', 'City'):
    if col in crime_df.columns:
        crime_df[col] = crime_df[col].astype(str).str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)

all_states = set(crime_df['State'].unique())
all_states.add('india')

all_districts = set(crime_df['District'].unique())
all_districts.add('india')

all_crimes = set(crime_df['Crime_Type'].unique())
all_crimes.add('homicide_online')

state_le = LabelEncoder().fit(list(all_states))
dist_le = LabelEncoder().fit(list(all_districts))
crime_le = LabelEncoder().fit(list(all_crimes))

state_mapping = {cl: int(val) for cl, val in zip(state_le.classes_, state_le.transform(state_le.classes_))}
dist_mapping = {cl: int(val) for cl, val in zip(dist_le.classes_, dist_le.transform(dist_le.classes_))}
crime_mapping = {cl: int(val) for cl, val in zip(crime_le.classes_, crime_le.transform(crime_le.classes_))}

with open(repo_root / 'backend' / 'outputs' / 'encoders.json', 'w') as f:
    json.dump({'state': state_mapping, 'district': dist_mapping, 'crime': crime_mapping}, f, indent=2)

print("Encoders saved successfully.")
