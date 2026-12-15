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
     * @param loopCount int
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
        // ********************************************************************************************************
        // ********************************* FixMe : Human Readable Code ******************************************
        // ********************************************************************************************************
        int m = labelRowMatrix.columns();
        INDArray[][] allZtensors = new INDArray[this.layerCount][m];  //Each zTensor (1 x n_i x 1) dim.

        INDArray[] newWeightTensors = new INDArray[this.layerCount];
        INDArray[] newBiasTensors   = new INDArray[this.layerCount];

        for (int loopIndex = 0; loopIndex < loopCount; loopIndex++){
            // Fill all layers' zTensors : 
                INDArray aInputMatrix = featureMatrix;
                for (int layerIndex = 0; layerIndex < this.layerCount; layerIndex++){
                    Layer layer_layerIndex = this.getLayers()[layerIndex];

                    INDArray layerIndex_zMatrix = layer_layerIndex.getZmatrix2dTensor(aInputMatrix);
                    allZtensors[layerIndex] = layer_layerIndex.getZ_3dTensor(layerIndex_zMatrix);
                    
                    aInputMatrix = layer_layerIndex.getActivationFunction()
                        .applyWith2DTensor(layerIndex_zMatrix);

                    // Initial newWeight and newBias Tenors : 
                        newWeightTensors[layerIndex] = Nd4j.zerosLike(
                            layer_layerIndex.getWeightTensor()
                        );
                        newBiasTensors[layerIndex] = Nd4j.zerosLike(
                            layer_layerIndex.getBiasTensor()
                        );
                    // **************************************
                }
            // ***************************

            // INDArray predictionMatrix2dTensor = aInputMatrix;
                INDArray nnPrediction3dTensor = this.convertFromPredictioMatrixToPredictionTensor(aInputMatrix);
            INDArray label3dTensor = labelRowMatrix.reshape(m, 1, 1).dup();

            // (Output Layer should has 1 neuron.. ???)  dLoss_dzLast section :
                INDArray dLoss_dzLast_3dTensor;
                ActivationFunction outputLayerActivationFunc = this.getLayers()[this.layerCount-1].getActivationFunction();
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
                            this.convertFromZ_1_nLast_1_TensorArray_to_Z_m_nLast_1(allZtensors[this.layerCount-1])
                        );
                        dLoss_dzLast_3dTensor = dLoss_dyHat_tensor.mul(dgLast_dzLast);
                }

                INDArray[] dLoss_dzLast_1_nLast_1_tensorArray = this.convertFromZ_m_nLast_1_TensorToZ_1_nLast_1_mCount_Tensors(
                    dLoss_dzLast_3dTensor
                );
            // *************

            // Calculate new_parameters section :
                // DLoss(zLast) ready.
                // Sample by sample DzLast(W_i) and DzLast(B_i) : 
                    for (int sampleIndex = 0; sampleIndex < m; sampleIndex++){
                        //         (1 x 1)         (If output Layer has 1 neuron.)
                        INDArray sampleIndex_DzLast = dLoss_dzLast_1_nLast_1_tensorArray[sampleIndex];

                        INDArray lastLayerInputTensor = featureMatrix.getColumn(sampleIndex)
                            .reshape(1, featureMatrix.rows(), 1);
                        if (this.layerCount > 1){
                            INDArray zTensorSampleIndexSecondLast = allZtensors[this.layerCount-2][sampleIndex];
                            lastLayerInputTensor = this.getLayers()[this.layerCount-2].getActivationFunction()
                                .apply(zTensorSampleIndexSecondLast);
                        } 

                        newWeightTensors[this.layerCount-1].addi(
                            sampleIndex_DzLast.mul(                   // (1 x n_{l-1})
                                this.getLayers()[this.layerCount-1].dZ_dW(lastLayerInputTensor)
                            )  // ----> (1 x n_{l-1}) (last layer weight matrix size)
                        );
                        newBiasTensors[this.layerCount-1].addi(
                            sampleIndex_DzLast.dup() // ---> (1 x 1) (last layer bias matrix size)
                        );
                        
                        if (this.layerCount > 1){
                            // Initial :                   
                            //      (1 x n_{l-1})         (1 x 1)
                            //  (n_{l-1} x n_{l-2})        
                            INDArray aOutputTensor =  sampleIndex_DzLast.mul(
                                this.getLayers()[this.layerCount-1].getWeightTensor() // (1 x n_{l-1}) 
                            );
                            for (int layerIndexInverse = this.layerCount-2; layerIndexInverse > -1; layerIndexInverse--){
                                ActivationFunction activationFunctionLayerInverse = 
                                    this.getLayers()[layerIndexInverse].getActivationFunction();
                                INDArray zTensorSampleIndex = allZtensors[layerIndexInverse][sampleIndex];
                                INDArray dgLayerIndexInverse_dz = activationFunctionLayerInverse.dg_dz(zTensorSampleIndex);

                                // -------------
                                INDArray layerIndexInverseLayerInputTensor = featureMatrix.getColumn(sampleIndex)
                                    .reshape(1, featureMatrix.rows(), 1);
                                if (layerIndexInverse != 0){
                                    INDArray zTensorSampleIndexLayerIndexInverseBefore = allZtensors[layerIndexInverse-1][sampleIndex];
                                    layerIndexInverseLayerInputTensor = this.getLayers()[layerIndexInverse-1].getActivationFunction()
                                        .apply(zTensorSampleIndexLayerIndexInverseBefore);
                                }
                                // Initial :
                                //         (n_{l-1} x 1)             (1 x n_{l-1})-->(n_{l-1} x 1)
                                //         (n_{l-2} x n_{l-1})     (n_{l-1} x n_{l-2})->(n_{l-2} x n_{l-1}) 
                                INDArray dLoss_dzLayerInverseIndex = aOutputTensor.permute(0, 2, 1)
                                    .mul(dgLayerIndexInverse_dz /* (n_{l-1} x 1) */);
                                //                                 (n_{l-2} x 1)    

                                newWeightTensors[layerIndexInverse].addi(
                                    //     (n_{l-1} x 1)   
                                    // (n_{l-2} x n_{l-1})
                                    dLoss_dzLayerInverseIndex.mul(
                                        this.getLayers()[layerIndexInverse].dZ_dW(layerIndexInverseLayerInputTensor)// (1 x n_{l-2})
                                        //                                                                             (1 x n_{l-3})            
                                    )   // (n_{l-1} x n_{l-2}) 
                                    //     (n_{l-2} x n_{l-3})
                                );
                                newBiasTensors[layerIndexInverse].addi(
                                    dLoss_dzLayerInverseIndex  // (n_{l-1} x 1)  
                                    //                          (n_{l-2} x n_{l-1})
                                );

                             // Second :
                             //(n_{l-1} x n_{l-2})        (n_{l-1} x 1)  
                             //    ERROR              (n_{l-2} x n_{l-1}) <--- required TRANSPOSE and MATMUL
                                // aOutputTensor = dLoss_dzLayerInverseIndex.mul(
                                //     this.getLayers()[layerIndexInverse].getWeightTensor()  // (n_{l-1} x n_{l-2})
                                //     //                                                        (n_{l-2} x n_{l-3})
                                // );

                             // Second :
                             //(n_{l-1} x n_{l-2})       
                             //(n_{l-1} x n_{l-3}) 
                                if (layerIndexInverse > 0)                    
                                    aOutputTensor = Nd4j.matmul(
                                        dLoss_dzLayerInverseIndex.permute(0, 2, 1), // (n_{l-1} x n_{l-2})
                                        this.getLayers()[layerIndexInverse].getWeightTensor()     // (n_{l-2} x n_{l-3})
                                    );
                            }
                        }
                    }
                // **********************************************
            // **********************************

            // Assign new_parameters to layers :
                for (int layerIndex = 0; layerIndex < this.layerCount; layerIndex++){
                    // Mean derivatives :
                    newWeightTensors[layerIndex].divi(m);
                    newBiasTensors[layerIndex].divi(m);

                    Layer layer_layerIndex = this.getLayers()[layerIndex];
                    layer_layerIndex.updateWeightTensor(
                        newWeightTensors[layerIndex].muli((-1.0f)*learningRate).addi( layer_layerIndex.getWeightTensor() )
                    );
                    layer_layerIndex.updateBiasTensor(
                        newBiasTensors[layerIndex].muli((-1.0f)*learningRate).addi( layer_layerIndex.getBiasTensor() )
                    );
                }
            // *********************************

            if (loopIndex % 100 == 0){
                nnPrediction3dTensor = this.applyResult3dTensor(featureMatrix);
                INDArray lossTensor = lossFunction.calculteLoss(nnPrediction3dTensor, label3dTensor);
                float cost = CostFunctionForOutputLayerHasOneNeuron.calculateCost(lossTensor);
                System.out.printf("loopIndex = %d, cost = %f\n", 
                    loopIndex+1, cost
                );
            }
        }

        return this;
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
