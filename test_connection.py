import cdsapi
import os

if os.path.exists('.cdsapirc'):
    os.environ['CDSAPI_RC'] = os.path.abspath('.cdsapirc')

c = cdsapi.Client()

try:
    c.retrieve(
        'reanalysis-era5-single-levels',
        {
            'product_type': 'reanalysis',
            'variable': '2m_temperature',
            'year': '2023',
            'month': '01',
            'day': '01',
            'time': '12:00',
            'format': 'netcdf',
        },
        'test_download.nc')
except Exception as e:
    print(f"Error Type: {type(e)}")
    print(f"Error: {e}")
    # cdsapi raises Exception but often wraps requests.exceptions.HTTPError
    # or it might be a custom cdsapi error.
    # Let's inspect everything.
    import traceback
    traceback.print_exc()
