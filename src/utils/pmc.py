#%%
from Bio import Entrez
import pandas as pd
import requests
import os
from bs4 import BeautifulSoup
from tqdm.auto import tqdm

# enter pubmed email here
Entrez.email = "yzeng@berkeley.edu"

#%% functions
def search_pubmed(query):
    handle = Entrez.esearch(db="pubmed", term=query, retmax=100)
    record = Entrez.read(handle)
    handle.close()
    return record["IdList"]

def fetch_article_details(id_list):
    ids = ",".join(id_list)
    handle = Entrez.efetch(db="pubmed", id=ids, rettype="medline", retmode="xml")
    records = Entrez.read(handle)
    handle.close()
    return records

def get_author_str(authors):
    author_list = []
    for author in authors:
        last_name = author.get('LastName', '')
        fore_name = author.get('ForeName', '')
        initials = author.get('Initials', '')
        name = ''
        if last_name and fore_name:
            name = f"{last_name}, {fore_name}"
        elif last_name and initials:
            name = f"{last_name}, {initials}"
        elif last_name:
            name = last_name
        elif fore_name:
            name = fore_name
        if name:
            author_list.append(name)
    return " and ".join(author_list)

def create_bibtex_citation(record):
    article = record.get('MedlineCitation', {}).get('Article', {})
    journal_info = article.get('Journal', {}).get('JournalIssue', {})
    pub_date = journal_info.get('PubDate', {})
    authors = article.get('AuthorList', [])
    author_str = get_author_str(authors)
    title = article.get('ArticleTitle', '')
    journal = article.get('Journal', {}).get('Title', '')
    year = pub_date.get('Year', 'n.d.')
    volume = journal_info.get('Volume', '')
    issue = journal_info.get('Issue', '')
    
    elocation_id = ''
    doi = ''
    if 'ELocationID' in article:
        for location in article['ELocationID']:
            if location.attributes.get('EIdType') == 'doi':
                doi = str(location)
            elif location.attributes.get('EIdType') == 'pii':
                elocation_id = str(location)

    pmid = record.get('MedlineCitation', {}).get('PMID', '')
    abstract_texts = article.get('Abstract', {}).get('AbstractText', [])
    if isinstance(abstract_texts, list):
        abstract = ' '.join(abstract_texts)
    else:
        abstract = abstract_texts or ''
    issn = record.get('MedlineCitation', {}).get('MedlineJournalInfo', {}).get('ISSNLinking', '')
    url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    eprint_url = ''
    article_ids = record.get('PubmedData', {}).get('ArticleIdList', [])
    for article_id in article_ids:
        if article_id.attributes.get('IdType') == 'pmc':
            pmcid = str(article_id)
            eprint_url = f"https://www.ncbi.nlm.nih.gov/pmc/articles/{pmcid}/"
            break
    publisher = article.get('Journal', {}).get('Publisher', '')

    # Construct BibTeX string
    bibtex = f"@article{{{authors[0]['LastName']}{year},\n"
    if author_str:
        bibtex += f"  author = {{{author_str}}},\n"
    if title:
        bibtex += f"  title = {{{title}}},\n"
    if journal:
        bibtex += f"  journal = {{{journal}}},\n"
    if volume:
        bibtex += f"  volume = {{{volume}}},\n"
    if issue:
        bibtex += f"  number = {{{issue}}},\n"
    if elocation_id:
        bibtex += f"  elocation-id = {{{elocation_id}}},\n"
    if year:
        bibtex += f"  year = {{{year}}},\n"
    if doi:
        bibtex += f"  doi = {{{doi}}},\n"
    if publisher:
        bibtex += f"  publisher = {{{publisher}}},\n"
    if abstract:
        bibtex += f"  abstract = {{{abstract}}},\n"
    if issn:
        bibtex += f"  issn = {{{issn}}},\n"
    if url:
        bibtex += f"  URL = {{{url}}},\n"
    if eprint_url:
        bibtex += f"  eprint = {{{eprint_url}}},\n"
    bibtex += "}"
    return bibtex

def extract_metadata(records):
    articles = []
    for record in records.get('PubmedArticle', []):
        article_data = {}
        article = record.get('MedlineCitation', {}).get('Article', {})
        pmid = record.get('MedlineCitation', {}).get('PMID', '')
        title = article.get('ArticleTitle', '')
        journal = article.get('Journal', {}).get('Title', '')
        pub_date = article.get('Journal', {}).get('JournalIssue', {}).get('PubDate', {})
        authors = article.get('AuthorList', [])
        author_list = [f"{author.get('LastName', '')} {author.get('ForeName', '')}".strip() for author in authors]
        abstract_texts = article.get('Abstract', {}).get('AbstractText', [])
        if isinstance(abstract_texts, list):
            abstract = ' '.join(abstract_texts)
        else:
            abstract = abstract_texts or ''
        bibtex = create_bibtex_citation(record)
        article_data = {
            'PMID': pmid,
            'First Author': author_list[0],
            'Last Author': author_list[-1],
            'Title': title,
            'Year Published': pub_date['Year'],
            'Journal': journal
        }
        # article_data = {
        #     'PMID': pmid,
        #     'Title': title,
        #     'Journal': journal,
        #     'PublicationDate': pub_date,
        #     'Authors': author_list,
        #     'Abstract': abstract,
        #     'BibTeX': bibtex
        # }
        articles.append(article_data)
    return pd.DataFrame(articles)

def download_article(pmid, directory='/home/mac/zengyi/MAC_Copilot/MAC_Vector_Database/papers/', timeout=10):
    if not os.path.exists(directory):
        os.makedirs(directory)
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/85.0.4183.102 Safari/537.36'
    }
    print("Locating PMC link on PubMed webpage...")
    try:
        response = requests.get(f'https://pubmed.ncbi.nlm.nih.gov/{pmid}/', headers=headers)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            t = soup.select_one('a.link-item.pmc')
            if t:
                pmc_url = t.get('href')
                print(f"Found PMC link: {pmc_url}")
                url = pmc_url
            else:
                print(f"Article {pmid} is not available for free download.")
                return pmid
            response = requests.get(url, allow_redirects=True, headers=headers)
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')
                pdf_url = None
                for i in range(2):
                    if i == 0:
                        t = soup.select_one('li.pdf-link.other_item a')
                        if t is not None:
                            pdf_url = t
                    elif i == 1:
                        li_tag = soup.select_one('li a[href$=".pdf"]')
                        if li_tag:
                            pdf_url = li_tag['href']
                        else:
                            print("PDF link not found under <li> class")
                if pdf_url:
                    print(f"Found PDF link: {pmc_url + pdf_url}")
                    url = pmc_url + pdf_url
            else:
                print(f"Failed to fetch PDF page, status code: {response.status_code}")
                return pmid
        else:
            print(f"Failed to reach PubMed page, status code: {response.status_code}")
            return pmid
    except requests.exceptions.Timeout:
        print(f"Request to PubMed timed out.")
        return pmid
    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")
        return pmid
    try:
        response = requests.get(url, allow_redirects=True, headers=headers, timeout=timeout)
        if response.status_code == 200:
            filename = f"{pmid}.pdf"
            filepath = os.path.join(directory, filename)
            with open(filepath, 'wb') as file:
                file.write(response.content)
            print(f"Downloaded {filename}")
        else:
            print(f"Failed to download article from {url}. Status code: {response.status_code}")
            return pmid
    # catch timeout errors
    except requests.exceptions.Timeout:
        print(f"Request to {url} timed out.")
        return pmid
    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")
        return pmid
    
# RUN EITHER CELL (1) or (2) TO GENERATE DESIRED PMIDs. 
# THEN RUN CELL (3) TO DOWNLOAD ALL PAPERS CORRESPONDING TO THE PMIDs
# RUN CELL (4) TO COMPILE METADATA OF ALL PAPERS CORRESPONDING TO THE PMIDs INTO A CSV FILE

#%% (1) return pubmed IDs of literature relevant to query
pmids = search_pubmed("Adam Boxer UCSF")
print(pmids)

#%% (2) scrape names of faculty from college/university websites to use as query
def scrape_faculty():
    names = []
    for i in range(5):
        if not i: 
            response = requests.get('https://memory.ucsf.edu/people?field_job_type_tid=4776&field_fields_of_interest_tid=All&field_person_first_name_value=&field_person_last_name_value=')
        else:
            response = requests.get(f'https://memory.ucsf.edu/people?field_job_type_tid=4776&field_fields_of_interest_tid=All&field_person_first_name_value=&field_person_last_name_value=&page={i}')
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            h4_tags = soup.find_all('h4')
            for h4 in h4_tags:
                a_tag = h4.find('a')
                if a_tag:
                    name = a_tag.get_text(strip=True)
                    names.append(name)
        else:
            print("Failed to retrieve the webpage.")
    return [name.split(",")[0].strip() for name in names] if names else None


pmids = []
names = scrape_faculty()
for name in names:
    t = search_pubmed(name + " UCSF")
    print(t)
    pmids.extend(t)
pmids = list(set(pmids))
print(pmids)

#%% (3) DOWNLOAD ARTICLES
for pmid in tqdm(pmids, leave=True):
    tqdm.write(f"\n　Downloading article {pmid}")
    download_article(pmid)

#%% (4) EXTRACT METADATA AND COMPILE INTO CSV
records = fetch_article_details(pmids)
articles_df = extract_metadata(records)
csv_file_path = '/home/mac/zengyi/MAC_Copilot/MAC_Vector_Database/paper_details.csv'
articles_df.to_csv(csv_file_path, index=False)

print(f"CSV file saved at {csv_file_path}")
# %%
