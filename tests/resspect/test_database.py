# Copyright 2020 resspect software
# Author: Emille E. O. Ishida
#
# created on 30 March 2021
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pandas as pd
import pytest

from resspect import DataBase


def test_load_bazin_features(test_data_path):
    """Test loading Bazin features."""

    # test full light curve case
    fname1 = str(test_data_path / "Bazin.csv") 

    data1 = DataBase()
    data1.load_features(path_to_file=fname1,
                        screen=True, survey='DES', sample=None, feature_extractor='Bazin')

    # read data independently
    data_temp1 = pd.read_csv(fname1)

    sizes1 = len(data_temp1.keys()) == \
            len(data1.features_names) - 1 + len(data1.metadata_names)

    queryable1 = 'queryable' in data1.metadata_names

    # test time domain case
    fname2 = str(test_data_path / 'day_20.dat')

    data2 = DataBase()
    data2.load_features(path_to_file=fname2, screen=True,
                        survey='DES', sample=None, feature_extractor='Bazin')

    data_temp2 = pd.read_csv(fname2)

    sizes2 = len(data_temp2.keys()) == len(data2.features_names) + \
                                len(data2.metadata_names)

    queryable2 = 'queryable' in data2.metadata_names

    assert (sizes1 and queryable1)
    assert (sizes2 and queryable2)


def test_update_samples_keeps_caller_query_list():
    """update_samples must not change the list of indices it is given.

    The time-domain loop counts that list after the call to decide how many
    queried objects to save; if one entry is removed, one object per night is
    dropped from the saved query and metrics files.
    """
    names = ['id', 'redshift', 'type', 'code']
    pool = pd.DataFrame({'id': [10, 11, 12, 13, 14],
                         'redshift': [0.1, 0.2, 0.3, 0.4, 0.5],
                         'type': ['Ia', 'II', 'Ia', 'Ibc', 'II'],
                         'code': [1, 2, 1, 3, 2]})

    data = DataBase()
    data.metadata_names = names
    data.pool_metadata = pool
    data.pool_features = np.arange(10.0).reshape(5, 2)
    data.pool_labels = np.array([1, 0, 1, 0, 0])
    data.train_metadata = pd.DataFrame(columns=names)
    data.train_features = np.empty((0, 2))
    data.train_labels = np.array([])
    data.test_metadata = pd.DataFrame(columns=names)
    data.validation_metadata = pd.DataFrame(columns=names)

    query = [0, 2, 4]
    data.update_samples(query, epoch=5)

    assert query == [0, 2, 4]
    assert list(data.train_metadata['id']) == [10, 12, 14]
    assert list(data.pool_metadata['id']) == [11, 13]
    assert [row[0] for row in data.queried_sample] == [5, 5, 5]


def test_sep_files_labels_follow_positions_in_update_samples():
    """With sep_files=True, labels must be arrays, so update_samples pairs each
    queried object's features with its own label.

    build_orig_samples(sep_files=True) used to store the labels as pandas
    Series. update_samples takes features by position but read labels by
    index label, so once one queried object was removed, a later query (its
    position renumbered) got a neighbouring object's label, or a KeyError.
    """
    from resspect.feature_extractors.malanchev import Malanchev

    names = ['id', 'redshift', 'type', 'code', 'queryable']
    pool = pd.DataFrame({'id': [10, 11, 12, 13, 14],
                         'redshift': [0.1, 0.2, 0.3, 0.4, 0.5],
                         'type': ['II', 'Ia', 'II', 'II', 'Ia'],
                         'code': [2, 1, 2, 2, 1],
                         'queryable': True})
    empty = pd.DataFrame(columns=names)

    data = DataBase()
    data.feature_extractor_class = Malanchev
    data.metadata_names = names
    data.pool_metadata = pool
    data.pool_features = np.arange(10.0).reshape(5, 2)
    data.train_metadata = empty.copy()
    data.train_features = np.empty((0, 2))
    data.test_metadata = empty.copy()
    data.validation_metadata = empty.copy()
    data.build_orig_samples(nclass=2, queryable=True, sep_files=True)

    assert isinstance(data.pool_labels, np.ndarray)
    assert list(data.pool_labels) == [0, 1, 0, 0, 1]

    # query positions 1 then 4: after 1 is removed, 4 becomes 3 (object 14, an Ia)
    data.update_samples([1, 4], epoch=5, queryable=True)
    assert list(data.train_metadata['id']) == [11, 14]
    assert list(np.asarray(data.train_labels).astype(int)) == [1, 1]
    assert list(data.pool_metadata['id']) == [10, 12, 13]
    assert list(data.pool_labels) == [0, 0, 0]


if __name__ == '__main__':
    pytest.main()
