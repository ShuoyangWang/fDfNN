source("3d.R")
setwd("m=5")
K=5
for(i in 1:50){
  set.seed(i+10086)
  #training
  n0=n1=300; M1=M2=M3=5
  for(k in 1:K){
    Data=Data_5(n0, n1, M1, M2, M3, k)
    J1=J2=J3=4; J.opt=30
    S1=seq(0, 1, length.out=M1)
    S2=seq(0, 1, length.out=M2)
    S3=seq(0, 1, length.out=M2)
    Score=lapply(Data[1:2], score_extract, J1, J2, J3, J.opt, M1, M2, M3)
    label=Data$label
    Score=do.call(rbind, Score)
    name.1=paste0("trainX",i,"_", k, ".csv")
    name.2=paste0("trainY",i,"_", k, ".csv")
    write.csv(Score, file=name.1, row.names = FALSE, col.names = FALSE)
    write.csv(label, file=name.2, row.names = FALSE, col.names = FALSE)
  }
  #testing
  n0=n1=1000
  Data=Data_5(n0, n1, M1, M2, M3, k)
  Score=lapply(Data[1:2], score_extract, J1, J2, J3, J.opt, M1, M2, M3)
  label=Data$label
  Score=do.call(rbind, Score)
  name.1=paste0("testX",i,".csv")
  name.2=paste0("testY",i,".csv")
  write.csv(Score, file=name.1, row.names = FALSE, col.names = FALSE)
  write.csv(label, file=name.2, row.names = FALSE, col.names = FALSE)
}
