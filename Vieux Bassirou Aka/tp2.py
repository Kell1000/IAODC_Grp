import os
import urllib.parse
import requests
from bs4 import BeautifulSoup

nb_pages = 10

def download_file(pdf_bytes, filename):
    # filename is a bare file name (no "https://..." path), see below
    with open(filename, "wb") as file:
        file.write(pdf_bytes)

# range end is exclusive: nb_pages + 1 to really fetch pages 1..nb_pages
for n_page in range(1, nb_pages + 1):
    url_i = 'https://core.ac.uk/search/?q=EARNING&page=' 
    url_page = url_i + str(n_page)
    print('HTTP GET: %s' % url_page)
    response = requests.get(url_page, timeout=30)
    # parse content
    content = BeautifulSoup(response.text, 'lxml')
    # extract urls referencing PDF documents
    all_urls = content.find_all('a', href=True)
    # loop over all urls (inside the page loop: every page is processed)
    for url in all_urls:
        try:
            if 'pdf' in url['href']:
                #init pdf url
                pdf_url=''

                #append base url if no 'https' avaliable in url
                if 'https' not in url ['href']:
                    pdf_url = 'https://core.ac.uk/' + url ['href']
                else:
                    pdf_url = url ['href']
                
                # male HTTP GET request to fetch pdf bytes (downloaded once)
                print('HTTP GET: %s' % pdf_url)
                pdf_response = requests.get(pdf_url, timeout=60)
                pdf_response.raise_for_status()
                
                # extract pdf file name: last part of the URL path only
                path = urllib.parse.urlparse(pdf_response.url).path
                filename = os.path.basename(urllib.parse.unquote(path)) or 'document'
                if not filename.lower().endswith('.pdf'):
                    filename += '.pdf'
                download_file(pdf_response.content, filename)

        except Exception as error:
            # report the problem instead of hiding it
            print('  [!] %s : %s' % (url.get('href'), error))
