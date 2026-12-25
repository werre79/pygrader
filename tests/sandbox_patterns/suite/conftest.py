import pytest
from solution import Account


@pytest.fixture
def rich():
    return Account("Rich", 1000)
