package dev.bozlak.loader;

import org.nd4j.linalg.dataset.DataSet;

public interface DataSetLoader {

    /**
     * <b>WARNING : DataSet's getFeatures() method returns (sample_count x feature_count)(m x n_0) matrix !!</b>
     * @param filePath <b>root path is src/main/resources</b> for maven.
     * @return <b>FLOAT</b> org.nd4j.linalg.dataset.<b>DataSet</b>
     */
    DataSet loadDataset(String filePath);
}
