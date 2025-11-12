import requests

API_KEY = 'a42c943b2111512780b7eac08aa0f9d8c91834768fadebdd6064b84e6ec16049'
SHA256_HASHES = ['0001A76761CDACF9A12A72CA2C2F210A4A4D100B53E65D72BF7D569C8E478580']

for sha256 in SHA256_HASHES:
    url = f'https://androzoo.uni.lu/api/download?apikey={API_KEY}&sha256={sha256}'
    response = requests.get(url)
    if response.status_code == 200:
        with open(f'{sha256}.apk', 'wb') as f:
            f.write(response.content)
    else:
        print(f'Failed to download {sha256}')