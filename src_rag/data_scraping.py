import os
import ast
import time
from dotenv import load_dotenv
import pandas as pd
from Bio import Entrez


load_dotenv()

# Set the email address to avoid any potential issues with Entrez (required by NCBI)
email = os.getenv('EMAIL')
if email:
    Entrez.email = email

# Parse TOPICS_LIST from .env (stored as string representation of Python list)
topics_str = os.getenv('TOPICS_LIST')
topics = ast.literal_eval(topics_str) if topics_str else None

# Define date range (PubMed format: date range with [dp] for date published)
date_range = os.getenv('DATE_RANGE', '2022/01/01:2026/02/01[dp]')

# Search PubMed for each topic separately to ensure coverage across all topics
retmax_per_topic = int(os.getenv('NUMBER_OF_RECORDS', 15))
id_list = []

if not topics:
    print("No topics found in TOPICS_LIST. Exiting.")
    exit(0)

print(f"Searching {len(topics)} topics...")
for i, topic in enumerate(topics):
    topic_query = f'("{topic}"[Journal]) AND {date_range}'
    handle = Entrez.esearch(db='pubmed', retmax=retmax_per_topic, term=topic_query)
    record = Entrez.read(handle)
    handle.close()
    id_list.extend(record['IdList'])
    time.sleep(0.33)
    topic_display = topic[:60] + "..." if len(topic) > 60 else topic
    print(f"  Topic {i+1}/{len(topics)}: {topic_display} - found {len(record['IdList'])} records")

# Deduplicate PMIDs (same article can match multiple topics)
id_list = list(dict.fromkeys(id_list))
print(f"Total unique articles to fetch: {len(id_list)}")

if not id_list:
    print("No articles found. Exiting.")
    exit(0)

# DataFrame to store the extracted data
df = pd.DataFrame(columns=['PMID', 'Title', 'Abstract', 'Authors', 'Journal', 'Keywords', 'URL', 'Affiliations'])

# Fetch information for each record in the id_list
print("Fetching article details...")
for idx, pmid in enumerate(id_list):
    handle = Entrez.efetch(db='pubmed', id=pmid, retmode='xml')
    records = Entrez.read(handle)
    handle.close()
    time.sleep(0.33)
    if (idx + 1) % 10 == 0 or idx == 0:
        print(f"  Fetched {idx + 1}/{len(id_list)} articles...")

    # Process each PubMed article in the response
    for record in records.get('PubmedArticle', []):
        try:
            article = record.get('MedlineCitation', {}).get('Article', {})
            title = article.get('ArticleTitle', '')

            abstract = ''
            if 'Abstract' in article and 'AbstractText' in article.get('Abstract', {}):
                abstract_parts = article['Abstract']['AbstractText']
                if isinstance(abstract_parts, list):
                    abstract = ' '.join(
                        str(p.get('_content', p)) if isinstance(p, dict) else str(p)
                        for p in abstract_parts
                    )
                else:
                    abstract = str(abstract_parts)

            author_list = article.get('AuthorList', [])
            author_names = []
            for author in author_list:
                if author.get('CollectiveName'):
                    author_names.append(author['CollectiveName'])
                else:
                    name = (author.get('LastName', '') + ' ' + author.get('ForeName', '')).strip()
                    if name:
                        author_names.append(name)
            authors = ', '.join(author_names) if author_names else ''

            affiliations = []
            for author in author_list:
                aff_info = author.get('AffiliationInfo')
                if aff_info:
                    aff_list = aff_info if isinstance(aff_info, list) else [aff_info]
                    if aff_list:
                        affiliations.append(aff_list[0].get('Affiliation', ''))
            affiliations = '; '.join(filter(None, set(affiliations)))

            journal = article.get('Journal', {}).get('Title', '')
            keywords = ''
            mesh_list = record.get('MedlineCitation', {}).get('MeshHeadingList', [])
            if mesh_list:
                kw_names = []
                for kw in mesh_list:
                    desc = kw.get('DescriptorName', '')
                    kw_names.append(desc.get('_content', desc) if isinstance(desc, dict) else desc)
                keywords = ', '.join(filter(None, kw_names))
            url = f"https://www.ncbi.nlm.nih.gov/pubmed/{pmid}"

            new_row = pd.DataFrame({
                'PMID': [pmid],
                'Title': [title],
                'Abstract': [abstract],
                'Authors': [authors],
                'Journal': [journal],
                'Keywords': [keywords],
                'URL': [url],
                'Affiliations': [affiliations]
            })

            df = pd.concat([df, new_row], ignore_index=True)
        except (KeyError, TypeError) as e:
            print(f"  Skipped PMID {pmid}: {e}")

# Save DataFrame to an Excel file
output_path = 'data/PubMed_resultsx.xlsx'
output_dir = os.path.dirname(output_path)
if output_dir:
    os.makedirs(output_dir, exist_ok=True)
df.to_excel(output_path, index=False)
print(f"Done! Saved {len(df)} records to {output_path}")