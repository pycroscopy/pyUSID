import h5py
import numpy as np
import pytest
import sidpy

from pyUSID.io import hdf_utils, USIDataset


@pytest.mark.parametrize('axis_order', [(0, 1, 2, 3), (0, 2, 1, 3), (2, 0, 3, 1),
                                        (3, 1, 2, 0)])
@pytest.mark.parametrize('reverse_assignment', [False, True])
def test_write_sidpy_dataset_preserves_coordinates(tmp_path, axis_order, reverse_assignment):
    # Values are unique for every combination of position and spectral indices.
    data = np.arange(120).reshape(2, 3, 4, 5)
    dims = [
        sidpy.Dimension([1, 2], name='X', units='nm', dimension_type='spatial'),
        sidpy.Dimension([4, 5, 6], name='Y', units='nm', dimension_type='spatial'),
        sidpy.Dimension([10, 20, 30, 40], name='Bias', units='V', dimension_type='spectral'),
        sidpy.Dimension([100, 200, 300, 400, 500], name='Time', units='s', dimension_type='spectral'),
    ]
    reordered = data.transpose(axis_order)
    dataset = sidpy.Dataset.from_array(reordered, title='Current',
                                       chunks=(1, 2, 2, 3), units='nA', quantity='Current')
    indices = list(enumerate(axis_order))
    if reverse_assignment:
        dataset.del_dimension()
        indices.reverse()
    for axis, dim in indices:
        dataset.set_dimension(axis, dims[dim])

    pos_axes = [dim for dim in axis_order if dim in (0, 1)]
    spec_axes = [dim for dim in axis_order if dim in (2, 3)]
    pos_dims = [dims[dim] for dim in pos_axes]
    spec_dims = [dims[dim] for dim in spec_axes]

    with h5py.File(tmp_path / 'test.h5', mode='w') as h5_file:
        main = hdf_utils.write_sidpy_dataset(dataset, h5_file)
        assert isinstance(main, USIDataset)
        assert main.shape == (6, 20)
        assert main.pos_dim_labels == [dim.name for dim in pos_dims]
        assert main.spec_dim_labels == [dim.name for dim in spec_dims]
        np.testing.assert_array_equal(main[()], data.transpose(pos_axes + spec_axes).reshape(6, 20))
        np.testing.assert_array_equal(main.h5_pos_vals[()],
                                      [[x, y] for x in pos_dims[0].values for y in pos_dims[1].values])
        np.testing.assert_array_equal(main.h5_spec_vals[()],
                                      np.array([[b, t] for b in spec_dims[0].values
                                                for t in spec_dims[1].values]).T)
        assert main.attrs['quantity'] == 'Current'
        assert main.attrs['units'] == 'nA'
