import pandas as pd, requests
from bs4 import BeautifulSoup

import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.common.exceptions import TimeoutException, WebDriverException

from first_webscrape import get_all_fights_links, scrape_past_fight
from preprocess import main as preprocess_main
from df_fights_creation import main as df_fights_main
from odds_data import MANUAL_ODDS_PATH, main as odds_main, pair_key, parse_dates

HISTORY_PATH = "data/historical_predictions.csv"

def get_past_event_links(url, driver):
    """
    Retrieves all UFC event links that occurred after the most recent date found in the existing raw dataset.
    These events are considered "new" and need to be scraped.

    Args:
        url (str): URL containing the list of completed UFC events.

    Returns:
        list: A list of URLs (strings) corresponding to new UFC events to scrape.
    """

    # Load the existing raw dataset
    try:
        df = pd.read_csv("data/all_ufc_data_raw.csv", low_memory=False)
    except FileNotFoundError:
        print("Error: The file 'data/all_ufc_data_raw.csv' was not found.")
        return None
    except Exception as e:
        print(f"An unexpected error occurred while reading the file: {e}")
        return None

    # Fights saved without statistics are incomplete: their events have to be scraped again
    df = df[df["Fighter_A_Totals_KD"].notna() | df["Fighter_B_Totals_KD"].notna()]
    
    # Extract and sort event dates from the dataset
    try:
        
        df['Date'] = df['Date'].astype(str)
        
        df['Date'] = (
            df['Date']
            .str.replace('Date:', '', regex=False)
            .str.replace(r'[^0-9\-\./]', '', regex=True)
            .str.strip()
        )
        
        df["Date"] = pd.to_datetime(df["Date"], format='%Y-%m-%d', errors='coerce')
        
        df['Date'] = df['Date'].dt.date
        
        df.sort_values(by='Date', ascending=False, inplace=True)
        last_date_data = df.iloc[0]["Date"]

        print(f'Last date with data is: {last_date_data}')
    except Exception as e:
        print(f"Error processing dates in existing data: {e}")
        return []

    # Fetch the HTML page containing all UFC events
    try:
        
        driver.get(url)
        WebDriverWait(driver, 20).until(
            EC.presence_of_element_located((By.CLASS_NAME, "b-statistics__table-events"))
        )
        
        soup = BeautifulSoup(driver.page_source, 'html.parser')
        
        """headers = {
            "User-Agent": 
                ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/127.0.0.1 Safari/537.36")
            }
        
        response = requests.get(url, headers=headers, timeout=20)
        soup = BeautifulSoup(response.text, 'html.parser')
        """
        # Locate the main event table and filter valid rows
        table = soup.find('table', class_='b-statistics__table-events')
        rows = table.find_all("tr", class_="b-statistics__table-row")[2:]
        rows = [row for row in rows if 'b-statistics__table-row_type_first' not in row.get('class', [])]
    except Exception as e:
        print(f"Error fetching or parsing the events page: {e}")
        return []
    
    event_links, n = [], 0

    # Iterate through event rows and collect links for newer events
    for row in rows[:-1]:
        if row is not None:
            try:
                col_tag = row.find("td", class_="b-statistics__table-col")
                content_tag = col_tag.find("i", class_="b-statistics__table-content")
                date_tag = content_tag.find("span", class_="b-statistics__date")
                
                # Extract and clean event date
                date = date_tag.get_text(strip=True) if date_tag else None
                date = date.replace("Date:", "").replace("Date :", "").strip() if date else None
                date = pd.to_datetime(date, errors='coerce').strftime('%Y-%m-%d') if not pd.isna(date) else None

                # Append events that are more recent than our last known date
                if date is not None:
                    if pd.to_datetime(date, errors='coerce') > pd.to_datetime(last_date_data, errors='coerce'):
                        print("Processing event date:", date)
                        event_link_tag = row.find("a", href = True)
                        event_link = event_link_tag['href'] if event_link_tag else None

                        event_links.append(event_link)
                        # print(f"Event number {n} obtained: {event_link}")
                        n += 1
                
                else:
                    break

            except Exception as e:
                print(f"Error processing row: {e}")
                continue
    
    print(f'{n} new events found after {last_date_data}.')
    return event_links

def calculate_winner_a(last_predictions, df_fights):
    """
    Settles past predictions with the actual results.

    Args:
        last_predictions (pd.DataFrame): The dataframe containing the last predictions made.
        df_fights (pd.DataFrame): All the fights with a known result.

    Returns:
        pd.DataFrame: The predictions whose fight has taken place, with 'Winner_A' filled in
        (empty for draws and no contests). The rest are left out: they are still pending.
    """

    fights = df_fights.assign(Date=parse_dates(df_fights["Date"]))
    results = {}
    for _, fight in fights.iterrows():
        winner = None
        if pd.notna(fight["Winner_A"]):
            winner = fight["Fighter_A_Name"] if fight["Winner_A"] == 1 else fight["Fighter_B_Name"]
        results[(pair_key(fight["Fighter_A_Name"], fight["Fighter_B_Name"]), fight["Date"])] = winner

    predictions = last_predictions.assign(Date=parse_dates(last_predictions["Date"]))
    keys = [(pair_key(a, b), date) for a, b, date in
            zip(predictions["Fighter_A_Name"], predictions["Fighter_B_Name"], predictions["Date"])]
    predictions["Winner_A"] = [
        None if results.get(key) is None else int(pair_key(results[key], "") == pair_key(name, ""))
        for key, name in zip(keys, predictions["Fighter_A_Name"])
    ]
    return predictions[[key in results for key in keys]]

def append_unique(path, new):
    """Append fights to a CSV, keeping only the last version of each fight."""
    new = new.assign(Date=parse_dates(new["Date"]).dt.strftime("%Y-%m-%d"))
    try:
        old = pd.read_csv(path)
        new = pd.concat([old.assign(Date=parse_dates(old["Date"]).dt.strftime("%Y-%m-%d")), new], ignore_index=True)
    except FileNotFoundError:
        pass
    pairs = [pair_key(a, b) for a, b in zip(new["Fighter_A_Name"], new["Fighter_B_Name"])]
    repeated = new.assign(pair=pairs).duplicated(["pair", "Date"], keep="last")
    new[~repeated].to_csv(path, index=False)

def refresh_data(url, driver):
    """
    Main function that refreshes the entire UFC dataset by:
    - Scraping new events since the last recorded date
    - Preprocessing the new data
    - Updating existing CSVs with the new content
    - Maintaining consistent data structure across all files

    Args:
        url (str): URL containing the list of completed UFC events.

    Returns:
        str: Message indicating the refresh status.
    """

    # Load the existing raw data    
    try:
        df = pd.read_csv("data/all_ufc_data_raw.csv", low_memory=False)
    except FileNotFoundError:
        print("Error: The file 'data/all_ufc_data_raw.csv' was not found.")
        return None
    except Exception as e:
        print(f"An unexpected error occurred while reading the file: {e}")
        return None
    
    # Get events after last date
    print("Starting to scrape new events...")
    try:
        event_links = get_past_event_links(url=url, driver=driver)
    except Exception as e:
        print(f"Error obtaining event links: {e}")
        return "No new events to scrape."

    if not event_links or event_links == []:
        return None
    print("Event links obtained.")
    
    all_fighters_data = []

    # Scrape all fights from new events
    for event_link in event_links:
        fight_links, event_date, event_location = get_all_fights_links(event_link, driver)
        for fight_link in fight_links:
            fighter_a, fighter_b = scrape_past_fight(fight_link, event_date, event_location, driver)
            all_fighters_data.append(fighter_a)
            all_fighters_data.append(fighter_b)
            # print(f"Fight data obtained: {fight_link}")
    
    # Create a dataframe with all new fights
    df_new = pd.DataFrame(all_fighters_data)

    # Without statistics a fight cannot be used, and it will be scraped again in the next refresh
    stats = df_new.reindex(columns=["Fighter_A_Totals_KD", "Fighter_B_Totals_KD"])
    without_stats = stats.isna().all(axis=1).sum() // 2
    if without_stats:
        print(f"Warning: {without_stats} of {len(df_new) // 2} fights were scraped without statistics.")
    
    # Append new data to existing raw data
    df = pd.concat([df, df_new], ignore_index=True)
    df.drop_duplicates(subset=['Name', 'Opponent', 'Date'], keep='last', inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    df.to_csv("data/all_ufc_data_raw.csv", index=False)
    print("Data scraped and saved to 'data/all_ufc_data_raw.csv'")
    
    # The odds typed by the user are stored with the names of the fighters
    try:
        last_predictions = pd.read_csv("data/last_predictions.csv")
        append_unique(MANUAL_ODDS_PATH, last_predictions[["Fighter_A_Name", "Fighter_B_Name", "Date", "Odds_A", "Odds_B"]])
    except FileNotFoundError:
        last_predictions = None

    # Rebuild every dataset from the raw data: the features of a fight need the whole history of its fighters
    if preprocess_main() is None:
        return None
    df_fights = df_fights_main()
    if df_fights is None:
        return None
    odds_main()

    if last_predictions is not None:
        settled = calculate_winner_a(last_predictions, df_fights)
        if not settled.empty:
            append_unique(HISTORY_PATH, settled)

    return "Data refresh completed successfully."


def main(url, driver):
    """
    Entry point for the update module.
    Calls `refresh_data()` and handles top-level exceptions.

    Args:
        url (str): URL containing the list of completed UFC events.

    Returns:
        str or None: Status message if successful, None otherwise.
    """
    
    print("........................................")
    print("Starting data refresh...")

    try:
        message = refresh_data(url, driver)
        return message
    except FileNotFoundError as e:
        print(f"File not found: {e}. Please check the CSV paths.")
        return None
    except requests.exceptions.RequestException as e:
        print(f"Network error during scraping: {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None

if __name__ == "__main__":
    main()