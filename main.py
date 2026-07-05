from app.services.paper_loader import PaperLoader


def main():
    loader = PaperLoader()
    df = loader.load_data()

    print(df.head())


if __name__ == "__main__":
    main()