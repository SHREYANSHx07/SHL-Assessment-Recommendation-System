from __future__ import annotations

import argparse
import re
import time
from pathlib import Path
from typing import List, Set
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from app.data_loader import save_catalog
from app.models import Assessment


BASE_CATALOG_URL = "https://www.shl.com/solutions/products/product-catalog/"


def is_product_url(url: str) -> bool:
    """
    Heuristic to detect SHL product detail pages.
    """
    return "/product-catalog/view/" in url


def crawl_catalog(base_url: str) -> List[Assessment]:
    """
    Crawl SHL product catalog starting from the base catalog URL and
    return a list of Assessment objects.
    """
    session = requests.Session()
    visited_pages: Set[str] = set()
    to_visit: List[str] = [base_url]
    product_urls: Set[str] = set()

    # Discover all product URLs by following catalog-level links.
    while to_visit:
        url = to_visit.pop()
        if url in visited_pages:
            continue
        visited_pages.add(url)

        try:
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
        except Exception:
            # Skip pages that fail to load, but continue crawling.
            continue

        soup = BeautifulSoup(resp.text, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            full_url = urljoin(url, href)
            # Normalize by removing fragments.
            full_url = full_url.split("#", maxsplit=1)[0]

            if is_product_url(full_url):
                product_urls.add(full_url)
            elif "/product-catalog/" in full_url and full_url not in visited_pages:
                # Likely a pagination or filter page – keep exploring.
                to_visit.append(full_url)

        # Be polite and avoid hammering the website.
        time.sleep(0.5)

    assessments: List[Assessment] = []

    # Fetch each product page and extract key attributes.
    for url in tqdm(sorted(product_urls), desc="Fetching product pages"):
        try:
            resp = session.get(url, timeout=20)
            resp.raise_for_status()
        except Exception:
            continue

        soup = BeautifulSoup(resp.text, "html.parser")

        # Name: try h1, then title tag, then fallback to URL.
        name_text = None
        h1 = soup.find("h1")
        if h1 and h1.get_text(strip=True):
            name_text = h1.get_text(strip=True)
        elif soup.title and soup.title.get_text(strip=True):
            name_text = soup.title.get_text(strip=True)
        else:
            name_text = url

        # Description: prefer meta description, then the first long paragraph.
        description = None
        meta_desc = soup.find("meta", attrs={"name": "description"})
        if meta_desc and meta_desc.get("content"):
            description = meta_desc["content"].strip()
        else:
            for p in soup.find_all("p"):
                text = p.get_text(" ", strip=True)
                if len(text) > 80:
                    description = text
                    break

        # Test type: try to infer a single character label (K, P, etc.) from text.
        test_type = None
        page_text = soup.get_text(" ", strip=True)
        match = re.search(r"Test Type\s*[:\-]?\s*([A-Z])", page_text)
        if match:
            test_type = match.group(1)

        # Derive a compact id from the URL slug.
        slug = urlparse(url).path.rstrip("/").split("/")[-1]

        assessments.append(
            Assessment(
                id=slug,
                name=name_text,
                url=url,
                description=description,
                test_type=test_type,
                source="crawl",
            )
        )

        time.sleep(0.3)

    return assessments


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crawl SHL assessment catalog and store as catalog.json."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=BASE_CATALOG_URL,
        help="Starting URL for SHL product catalog.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/catalog.json"),
        help="Path to output catalog JSON file.",
    )

    args = parser.parse_args()

    assessments = crawl_catalog(args.base_url)
    save_catalog(assessments, args.out)

    print(f"Saved {len(assessments)} assessments to {args.out}")


if __name__ == "__main__":
    main()


