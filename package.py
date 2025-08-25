import pkg_resources

packages = ["langchain_google_genai", "langchain-community", "pypdf", "chromadb", "python-dotenv"]

for package in packages:
    version = pkg_resources.get_distribution(package).version
    print(f"{package}=={version}")

