import pandas as pd

# ---------------------------
# 1. Load dengue data
# ---------------------------
dengue_raw = pd.read_csv("dengue_data.csv", skiprows=3)

# Keep only relevant columns
dengue_raw = dengue_raw.iloc[:, :15]

# Rename columns properly
dengue_raw.columns = ['sl_no', 'state', 
                      '2019_C','2019_D','2020_C','2020_D','2021_C','2021_D',
                      '2022_C','2022_D','2023_C','2023_D','2024_C','2024_D','2025_C']

# Sum C+D for each year
for year in ['2019','2020','2021','2022','2023','2024']:
    dengue_raw[year] = dengue_raw[f'{year}_C'] + dengue_raw[f'{year}_D']

# Melt to long format
dengue_long = pd.melt(
    dengue_raw, 
    id_vars=['state'], 
    value_vars=['2019','2020','2021','2022','2023','2024'], 
    var_name='year', 
    value_name='cases'
)

# Convert year to datetime
dengue_long['date'] = pd.to_datetime(dengue_long['year'] + '-01-01')

# Keep only needed columns
dengue_clean = dengue_long[['state','date','cases']].copy()
dengue_clean['state'] = dengue_clean['state'].str.strip().str.lower()

# ---------------------------
# 2. Load weather data
# ---------------------------
weather = pd.read_csv("weather_short.csv")
weather['city'] = weather['city'].str.strip().str.lower()
weather['date'] = pd.to_datetime(weather['date'], errors='coerce')

# ---------------------------
# 3. Map cities to states
# ---------------------------
# Extended city-to-state mapping to cover all dengue states
city_to_state = {
    'delhi': 'delhi',
    'mumbai': 'maharashtra',
    'pune': 'maharashtra',
    'nagpur': 'maharashtra',
    'bangalore': 'karnataka',
    'mysore': 'karnataka',
    'chennai': 'tamil nadu',
    'coimbatore': 'tamil nadu',
    'kolkata': 'west bengal',
    'darjeeling': 'west bengal',
    'hyderabad': 'telangana',
    'ahmedabad': 'gujarat',
    'surat': 'gujarat',
    'jaipur': 'rajasthan',
    'udaipur': 'rajasthan',
    'lucknow': 'uttar pradesh',
    'varanasi': 'uttar pradesh',
    'bengaluru': 'karnataka',
    'thiruvananthapuram': 'kerala',
    'kochi': 'kerala',
    'imphal': 'manipur',
    'kohima': 'nagaland',
    'aizawl': 'mizoram',
    'shillong': 'meghalaya',
    'gangtok': 'sikkim',
    'panaji': 'goa',
    'itc': 'chandigarh',
    'portblair': 'andaman & nicobar',
    'puducherry': 'puduchery',
    'daman': 'daman & diu',
    'silvassa': 'd&n haveli'
    # Add more if needed
}

weather['state'] = weather['city'].map(city_to_state)

# Drop unmapped cities
weather = weather.dropna(subset=['state'])

# Keep only relevant columns
weather = weather[['state','date','temperature_2m_max','temperature_2m_min',
                   'precipitation_sum','rain_sum','wind_speed_10m_max']].copy()

# ---------------------------
# 4. Aggregate weather per state per date
# ---------------------------
weather_state = weather.groupby(['state','date']).mean().reset_index()

# ---------------------------
# 5. Merge dengue and weather data
# ---------------------------
merged_df = pd.merge(dengue_clean, weather_state, how='left', on=['state','date'])

# ---------------------------
# 6. Save merged CSV
# ---------------------------
merged_df.to_csv("dengue_weather_merged_state.csv", index=False)

print("Merged dataset saved as 'dengue_weather_merged_state.csv'")
print(f"Number of rows after merge: {len(merged_df)}")
print("Dengue states:", dengue_clean['state'].unique())
print("Weather states:", weather_state['state'].unique())
print(merged_df.head())