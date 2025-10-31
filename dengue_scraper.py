from playwright.sync_api import sync_playwright
import pandas as pd

url = "https://ncvbdc.mohfw.gov.in/index4.php?lang=1&level=0&lid=3715&linkid=431"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page()
    page.goto(url)
    
    # Grab table rows
    rows = page.query_selector_all("table tr")
    data = []
    for row in rows:
        cols = row.query_selector_all("td")
        if cols:
            data.append([col.inner_text().strip() for col in cols])
    
    browser.close()

# Save to CSV
df = pd.DataFrame(data)
print(df.head())
df.to_csv("dengue_data.csv", index=False)