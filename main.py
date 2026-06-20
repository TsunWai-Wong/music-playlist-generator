from dotenv import load_dotenv
from etl.scraper import SongScraper

def main():
    print("Hello from pop-can!")
    load_dotenv()
    scraper = SongScraper(6657, 6661)
    scraper.scrape()



if __name__ == "__main__":
    main()
