package dev.bozlak.ann;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

public class ANNImpl implements ANN {

    private final Layer[] layers;

    public ANNImpl(Layer[] layerArray){
        this.validateLayers(layerArray);
        this.layers = layerArray;
    }

    @Override
    public INDArray apply(INDArray featureMatrix) {
        int layerCount = this.layers.length;
        INDArray predictMatrix = this.layers[0].apply(featureMatrix);

        for (int i = 1; i < layerCount; i++)
            predictMatrix = this.layers[i].apply(predictMatrix);
        return predictMatrix;
    }

    @Override
    public void train(
        float learningRate,
        int trainingStepCount,
        INDArray featureMatrix,
        INDArray labelColumnMatrix,
        LossFunction lossFunction
    ) {
        int m = featureMatrix.columns();
        int layerCount = this.layers.length;
        
        INDArray iThSampleColumnMatrix;
        INDArray[] aColumnMatrices = new INDArray[layerCount];

        INDArray iThSampleLabelMatrix;
        
        for (int iThSampleIndex = 0; iThSampleIndex < m; iThSampleIndex++){
            iThSampleColumnMatrix = featureMatrix.getColumn(iThSampleIndex, true);  // keepDim = true;
            iThSampleLabelMatrix = labelColumnMatrix.getRow(iThSampleIndex, true);  // keepDim = true;

            aColumnMatrices[0] = this.layers[0].apply(iThSampleColumnMatrix);
            for (int layerIndex = 1; layerIndex < layerCount; layerIndex++){
                aColumnMatrices[layerIndex] = this.layers[layerIndex].apply( aColumnMatrices[layerIndex-1] );
            }

            for (int trainStepIndex = 0; trainStepIndex < trainingStepCount; trainStepIndex++){
                INDArray DLoss_aLastMatrix = lossFunction.dLoss_dyHat_matrix(
                    aColumnMatrices[layerCount-1], iThSampleLabelMatrix
                );  // DLoss_aLastMatrix = DLoss_nnPredictionMatrix. (1x1) dim. 

                // Parameters updating : 
                    for (int layerIndex = layerCount-1; layerIndex > -1; layerIndex--){
        
                        INDArray DLoss_aLayerOutputMatrix = DLoss_aLastMatrix.mmul( Nd4j.ones(1,1) );
                        // DLayer_layerOutputColumnMatrix Matrix Mul : 
                            for (int layerIndexMatMul = layerCount-1; layerIndexMatMul > layerIndex; layerIndexMatMul--){
                                INDArray DLayer_layerInputColumnMatrix 
                                    = this.layers[layerIndexMatMul].dLayerOutputColumnMatrix_dLayerInputColumnMatrix(
                                        aColumnMatrices[layerIndexMatMul-1]
                                    );

                                DLoss_aLayerOutputMatrix = DLoss_aLayerOutputMatrix.mmul(DLayer_layerInputColumnMatrix);
                            }
                        // *******************************************
                        DLoss_aLayerOutputMatrix = DLoss_aLayerOutputMatrix.transpose();  // DLoss_aLayerOutputMatrix --> RowMatrix

                        // DLoss_W_matrix and DLoss_B_matrix :
                            INDArray DLayerOutputColumnMatrix_W_matrix = this.layers[layerIndex].dLayerOutputColumnMatrix_dW_matrix(
                                aColumnMatrices[layerIndex-1]
                            );
                            INDArray DLoss_W_matrix = DLoss_aLayerOutputMatrix.mul(DLayerOutputColumnMatrix_W_matrix);

                            INDArray DLayerOutputColumnMatrix_B_columnMatrix = this.layers[layerIndex].dLayerOutputColumnMatrix_dB_matrix(
                                aColumnMatrices[layerIndex-1]
                            );
                            INDArray DLoss_B_columnMatrix = DLoss_aLayerOutputMatrix.mul(DLayerOutputColumnMatrix_B_columnMatrix);
                        // *********************************** 

                        // New_W_matrix and New_B_columnMatrix :
                            DLoss_W_matrix.muli((-1.0)*learningRate).addi(
                                this.layers[layerIndex].getWeightMatrix()
                            );
                            DLoss_B_columnMatrix.muli((-1.0)*learningRate).addi(
                                this.layers[layerIndex].getBiasMatrix()
                            );
                        // *************************************

                        // Updating current layer parameters : 
                            this.layers[layerIndex].updateWeightMatrix(DLoss_W_matrix);
                            this.layers[layerIndex].updateBiasMatrix(DLoss_B_columnMatrix);
                        // ***********************************

                        // Updating aColumnMatrices and DLoss_aLastMatrix : 
                            for (int forwardPropIndex = layerIndex; forwardPropIndex < layerCount-1; forwardPropIndex++){
                                if (forwardPropIndex != 0) {
                                    aColumnMatrices[forwardPropIndex] = this.layers[forwardPropIndex]
                                        .apply(aColumnMatrices[forwardPropIndex-1]);
                                } else {
                                    aColumnMatrices[forwardPropIndex] = this.layers[forwardPropIndex]
                                        .apply(iThSampleColumnMatrix);
                                }
                            }

                            DLoss_aLastMatrix = lossFunction.dLoss_dyHat_matrix(
                                aColumnMatrices[layerCount-1], iThSampleLabelMatrix
                            );
                        // ************************************************
                    }
                // *********************
            }
        }
        
    }

    @Override
    public Layer[] getLayers() {
        return this.layers;
    }

    @Override
    public int getLayerCount() {
        return this.layers.length;
    }

    public final void validateLayers(Layer[] layers) {
        int layerCount = this.layers.length;
        for (int i = 0; i < layerCount - 1; i++) {
            if (layers[i].getWeightMatrix().rows() != layers[i + 1].getWeightMatrix().columns()) {
                String message = String.format(
                        "Layer_%d weight matrix row size and Layer_%d weight matrix column size mismatch !!",
                        i + 1, 1 + 2);
                throw new RuntimeException(message);
            }
        }

        dev.bozlak.ann.activation_functions.ActivationFunction outputLayerActivationFunction = layers[layerCount - 1]
                .getActivationFunction().getEnumActivationFunction();
        if ((outputLayerActivationFunction == dev.bozlak.ann.activation_functions.ActivationFunction.IDENTITY ||
                outputLayerActivationFunction == dev.bozlak.ann.activation_functions.ActivationFunction.RELU ||
                outputLayerActivationFunction == dev.bozlak.ann.activation_functions.ActivationFunction.SIGMOID)
                && layers[layerCount - 1].getBiasMatrix().rows() != 1) {
            throw new RuntimeException("Output layer should has 1 neuron !!");
        }
    }

}
