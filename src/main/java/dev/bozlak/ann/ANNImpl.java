package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

import dev.bozlak.ann.activation_functions.SigmoidFunction;
import dev.bozlak.ann.loss_functions.DLoss_DzLast_Derivativable;

public class ANNImpl implements ANN {

    private final Layer[] layers;
    private final int layerCount;

    public ANNImpl(Layer... layers){
        this.layers = layers;
        this.layerCount = layers.length;
    }

    @Override
    public Layer[] getLayers() {
        return this.layers;
    }

    @Override
    public int getLayerCount() {
        return this.layerCount;
    }

    /**    
     * <b>m = dataset_sample_size</b><br>
     * <b>n_0 = feature_count</b>
     * @param datasetFeatureMatrix2dTensor <b>(n_0 x m) dim matrix (2D tensor)</b>
     * @return <b>(n_last x m) dim matrix (2D tensor). (For example, For sigmoid, ReLU, Linear -> n_last = 1. (1 x m) matrix)</b>
     */
    @Override
    public INDArray apply(INDArray datasetFeatureMatrix2dTensor) {
        INDArray predictionMatrix2dTensor = datasetFeatureMatrix2dTensor;

        for (int i = 0; i < this.layerCount; i++)
            predictionMatrix2dTensor = this.layers[i].applyWith2DTensor(predictionMatrix2dTensor);

        return predictionMatrix2dTensor;
    }

    @Override
    public INDArray applyResult3dTensor(INDArray datasetFeatureMatrix2dTensor) {
        INDArray predictionMatrix2dTensor = this.apply(datasetFeatureMatrix2dTensor);

        long nLast = predictionMatrix2dTensor.size(0);
        long m = predictionMatrix2dTensor.size(1);
        return predictionMatrix2dTensor.transpose().dup('c').reshape(m, nLast, 1);
    }

    /** 
     * @param learningRate float 
     * @param trainingStepCount int
     * @param lossFunction dev.bozlak.ann.LossFunction
     * @param featureMatrix INDArray - Should be <b>(feature_count x sample_size) dimension matrix (2D tensor).</b>
     * @param labelRowMatrix INDArry - Should be <b>(1 x sample_size) dimension matrix (2D tensor)</b>
     * @return trained ANN
     */
    @Override
    public ANN trainWithFullDatasetBatch(
        float learningRate, 
        int loopCount, 
        INDArray featureMatrix, 
        INDArray labelRowMatrix, 
        LossFunction lossFunction
    ) {
        int layerCount = this.getLayerCount();
        int m = labelRowMatrix.columns();
        INDArray[][] allZtensors = new INDArray[layerCount][m];     //Each zTensor (1 x n_i x 1) dim.
        INDArray[] dLoss_dzLast_1_nLast_1_tensorArray;

        for (int loopIndex = 0; loopIndex < loopCount; loopIndex++){
            // Fill all layers' zTensors : 
                INDArray aInputMatrix = featureMatrix;
                for (int layerIndex = 0; layerIndex < layerCount; layerIndex++){
                    INDArray layerIndex_zMatrix = this.getLayers()[layerIndex].getZmatrix2dTensor(aInputMatrix);
                    allZtensors[layerIndex] = this.getLayers()[layerIndex].getZ_3dTensor(layerIndex_zMatrix);
                    
                    aInputMatrix = this.getLayers()[layerIndex].getActivationFunction()
                        .applyWith2DTensor(layerIndex_zMatrix);
                }
            // ***************************

            // INDArray predictionMatrix2dTensor = aInputMatrix;
                INDArray nnPrediction3dTensor = this.convertFromPredictioMatrixToPredictionTensor(aInputMatrix);
            
            INDArray label3dTensor = labelRowMatrix.reshape(m, 1, 1).dup();

            // (Output Layer should has 1 neuron.. ???)  dLoss_dzLast section :
                INDArray dLoss_dzLast_3dTensor;
                ActivationFunction outputLayerActivationFunc = this.getLayers()[layerCount-1].getActivationFunction();
                if (
                    lossFunction instanceof DLoss_DzLast_Derivativable &&
                    outputLayerActivationFunc instanceof SigmoidFunction
                ){
                    dLoss_dzLast_3dTensor = ((DLoss_DzLast_Derivativable) lossFunction).dLoss_dzLast(
                        nnPrediction3dTensor, label3dTensor
                    );
                } else {
                        INDArray dLoss_dyHat_tensor = lossFunction.dLoss_dyHat(nnPrediction3dTensor, label3dTensor);
                        INDArray dgLast_dzLast = outputLayerActivationFunc.dg_dz(
                            this.convertFromZ_1_nLast_1_TensorArray_to_Z_m_nLast_1(allZtensors[layerCount-1])
                        );
                        dLoss_dzLast_3dTensor = dLoss_dyHat_tensor.mul(dgLast_dzLast);
                }

                dLoss_dzLast_1_nLast_1_tensorArray = this.convertFromZ_m_nLast_1_TensorToZ_1_nLast_1_mCount_Tensors(
                    dLoss_dzLast_3dTensor
                );
            // *************

            // Section
                
            // *********
        }

        throw new UnsupportedOperationException("Not supported yet.");
    }

    private INDArray convertFromPredictioMatrixToPredictionTensor(INDArray predictionMatrix2dTensor) {
        long nLast = predictionMatrix2dTensor.size(0);
        long m = predictionMatrix2dTensor.size(1);
        return predictionMatrix2dTensor.transpose().dup('c').reshape(m, nLast, 1);
    }

    /**
     * 
     * @param getZ_3dTensors_1_nLast_1 m size (1 x nLast x 1) tensor array. 
     * @return (m x nLast x 1) dim tensor.
     */
    private INDArray convertFromZ_1_nLast_1_TensorArray_to_Z_m_nLast_1(INDArray[] getZ_3dTensors_1_nLast_1){
        return Nd4j.concat(0, getZ_3dTensors_1_nLast_1);    
    }

    /**
     * 
     * @param z_m_nLast_1_Tensor INDArray -> (m x nLast x 1) dim tensor.
     * @return INDArray[] -> m size (1 x nLast x 1) tensor array. 
     */
    private INDArray[] convertFromZ_m_nLast_1_TensorToZ_1_nLast_1_mCount_Tensors(INDArray z_m_nLast_1_Tensor){
        int m = (int) z_m_nLast_1_Tensor.size(0);
        INDArray[] zTensors = new INDArray[m];

        for (int i = 0; i < m; i++) {
            zTensors[i] = z_m_nLast_1_Tensor
                .get(NDArrayIndex.interval(i, i + 1), NDArrayIndex.all(), NDArrayIndex.all())
                .dup('c');    
        }
        return zTensors;      
    }
}
