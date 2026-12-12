package dev.bozlak.ann.loss_functions;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.ops.transforms.Transforms;

import dev.bozlak.ann.ANN;
import dev.bozlak.ann.LossFunction;

public class BinaryCrossEntropy implements LossFunction, DL_Dz_Derivativable {

    private static final BinaryCrossEntropy INSTANCE = new BinaryCrossEntropy();

    private BinaryCrossEntropy(){}

    public static BinaryCrossEntropy getInstance(){
        return INSTANCE;
    }

    @Override
    public float dLoss_dNNPrediction(float nnPrediciton, float realLabel) {
        float down = (1 - nnPrediciton) * nnPrediciton; 
        return (nnPrediciton - realLabel) / down;
    }

    @Override
    public INDArray calculteLoss(
        ANN neuralNetwork, 
        INDArray datasetOrSingleSample, 
        INDArray labelsetOtSingleLable
    ) {
        INDArray nnPredicitonMatrix = neuralNetwork.apply(datasetOrSingleSample);

        INDArray oneMinusPredictionMatrix = nnPredicitonMatrix.mul(-1).addi(1);
        Transforms.log(nnPredicitonMatrix, false);          
        Transforms.log(oneMinusPredictionMatrix, false);    

        nnPredicitonMatrix.muli(labelsetOtSingleLable);
        INDArray oneMinusLabelMatrix = labelsetOtSingleLable.mul(-1).addi(1);     
        oneMinusPredictionMatrix.muli(oneMinusLabelMatrix);
        
        nnPredicitonMatrix.addi(oneMinusPredictionMatrix);
        return nnPredicitonMatrix.muli(-1);
    }

    @Override
    public INDArray dLoss_dz(INDArray nnPredictionMatrix, INDArray labelMatrix) {
        return labelMatrix.mul(-1).addi(nnPredictionMatrix);
    }

    @Override
    public INDArray dLoss_dyHat_matrix(INDArray nnPredictionMatrix, INDArray labelMatrix) {
        INDArray oneMinusYHatMatrix = nnPredictionMatrix.mul(-1).addi(1);
        oneMinusYHatMatrix.muli(nnPredictionMatrix);

        INDArray yHatMinusYMatrix = labelMatrix.mul(-1).addi(nnPredictionMatrix);
        return yHatMinusYMatrix.divi(oneMinusYHatMatrix);
    }
}
