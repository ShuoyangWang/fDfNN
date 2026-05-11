Fourier=function(s, M, j){
  k=j %/% 2
  
  if(j==1){
    return(1)
  }else if(j %% 2 == 0){
    return(sqrt(2/M)*cos(2*pi*k*s))
  }else if(j %% 2 != 0){
    return(sqrt(2/M)*sin(2*pi*k*s))
  }
}



score_extract=function(Data, J1, J2, J3, J.opt, M1, M2, M3){
  
  J=J1*J2*J3
  
  S1=seq(0, 1, length.out=M1)
  S2=seq(0, 1, length.out=M2)
  S3=seq(0, 1, length.out=M3)
  
  phi1=matrix(NA, M1, J1)
  for(m in 1:M1){
    for(j in 1:J1){
      phi1[m, j]=Fourier(S1[m], M1, j)
    }
  }
  phi2=matrix(NA, M2, J2)
  for(m in 1:M2){
    for(j in 1:J2){
      phi2[m, j]=Fourier(S2[m], M2, j)
    }
  }
  phi3=matrix(NA, M3, J3)
  for(m in 1:M3){
    for(j in 1:J3){
      phi3[m, j]=Fourier(S3[m], M3, j)
    }
  }
  
  phi=kronecker(t(phi3), kronecker(t(phi2), t(phi1))) #Note this order is important
  
  
  Score=matrix(NA, nrow(Data), J)
  
  for(i in 1:nrow(Data)){
    for(j in 1:J){
      Score[i, j] = mean(Data[i,]*phi[j,])
    }
  }
  
  
  Score=Score[,1:J.opt]
  
  return(Score=Score)
  
} 



Data_5=function(n0, n1, M1, M2, M3, k){
  S1=seq(0, 1, length.out=M1)
  S2=seq(0, 1, length.out=M2)
  S3=seq(0, 1, length.out=M3)
  
  
  
  eigen0=c(9, 8, 7, 6, 5, 4, 3, 2, 1); eigen1=c(9, 8, 7, 6, 5, 4, 3, 2, 1)
  mu0=rep(2, 9); mu1=rep(0, 9)
  
  xi0=cbind(rnorm(n0, mu0[1], eigen0[1]), rnorm(n0, mu0[2], eigen0[2]), rnorm(n0, mu0[3], eigen0[3]), rnorm(n0, mu0[4], eigen0[4]), rnorm(n0, mu0[5], eigen0[5]), 
            rnorm(n0, mu0[6], eigen0[6]), rnorm(n0, mu0[7], eigen0[7]), rnorm(n0, mu0[8], eigen0[8]), rnorm(n0, mu0[9], eigen0[9]))
  xi1=cbind(rnorm(n1, mu1[1], eigen1[1]), rnorm(n1, mu1[2], eigen1[2]), rnorm(n1, mu1[3], eigen1[3]), rnorm(n1, mu1[4], eigen1[4]), rnorm(n1, mu1[5], eigen1[5]),
            rnorm(n1, mu1[6], eigen1[6]), rnorm(n1, mu1[7], eigen1[7]), rnorm(n1, mu1[8], eigen1[8]), rnorm(n1, mu1[9], eigen1[9]))
  
  error0 = matrix(0,n0,9)
  error1 = matrix(0,n1,9)
  
  error0[,2*k-1]=rnorm(n0,0,1)
  error1[,2*k-1]=rnorm(n1,0,1)
  
  xi0 = xi0 + error0
  xi1 = xi1 + error1
  
  SS1=rep(S1, M2*M3)
  SS2=rep(rep(S2, each=M1),M3)
  SS3=rep(S3, each=M1*M2)
  
  
  BB1=SS1; BB2=SS2; BB3=SS3 
  
  BB4=(SS1)*(SS2); BB5=(SS1)*(SS3); BB6=(SS2)*(SS3);  
  
  BB7=(SS1)^2; BB8=(SS2)^2; BB9=(SS3)^2  
  
  
  BB=rbind(BB1, BB2, BB3, BB4, BB5, BB6, BB7, BB8, BB9)
  
  X_0=as.matrix(xi0%*%BB)
  X_1=as.matrix(xi1%*%BB)
  
  label = c(rep(0,n0),rep(1,n1))
  
  list(X_0=X_0, X_1=X_1, label=label)
}









Data_6=function(n0, n1, M1, M2, M3, k){
  S1=seq(0, 1, length.out=M1)
  S2=seq(0, 1, length.out=M2)
  S3=seq(0, 1, length.out=M3)
  
  
  
  eigen0=c(9, 8, 7, 6, 5, 4, 3, 2, 1); eigen1=c(5.5,5,4.5,4,3.5,3,2.5,2,1.5)
  mu0=rep(0, 9); mu1=rep(0, 9)
  
  xi0=cbind(rnorm(n0, mu0[1], eigen0[1]), rnorm(n0, mu0[2], eigen0[2]), rnorm(n0, mu0[3], eigen0[3]), rnorm(n0, mu0[4], eigen0[4]), rnorm(n0, mu0[5], eigen0[5]), 
            rnorm(n0, mu0[6], eigen0[6]), rnorm(n0, mu0[7], eigen0[7]), rnorm(n0, mu0[8], eigen0[8]), rnorm(n0, mu0[9], eigen0[9]))
  xi1=cbind(rnorm(n1, mu1[1], eigen1[1]), rnorm(n1, mu1[2], eigen1[2]), rnorm(n1, mu1[3], eigen1[3]), rnorm(n1, mu1[4], eigen1[4]), rnorm(n1, mu1[5], eigen1[5]),
            rnorm(n1, mu1[6], eigen1[6]), rnorm(n1, mu1[7], eigen1[7]), rnorm(n1, mu1[8], eigen1[8]), rnorm(n1, mu1[9], eigen1[9]))
  
  error0 = matrix(0,n0,9)
  error1 = matrix(0,n1,9)
  
  error0[,2*k-1]=rnorm(n0,0,1)
  error1[,2*k-1]=rnorm(n1,0,1)
  
  xi0 = xi0 + error0
  xi1 = xi1 + error1
  
  SS1=rep(S1, M2*M3)
  SS2=rep(rep(S2, each=M1),M3)
  SS3=rep(S3, each=M1*M2)
  
  
  BB1=SS1; BB2=SS2; BB3=SS3 
  
  BB4=(SS1)*(SS2); BB5=(SS1)*(SS3); BB6=(SS2)*(SS3);  
  
  BB7=(SS1)^2; BB8=(SS2)^2; BB9=(SS3)^2  
  
  
  BB=rbind(BB1, BB2, BB3, BB4, BB5, BB6, BB7, BB8, BB9)
  
  X_0=as.matrix(xi0%*%BB)
  X_1=as.matrix(xi1%*%BB)
  
  label = c(rep(0,n0),rep(1,n1))
  
  list(X_0=X_0, X_1=X_1, label=label)
}







Data_7=function(n0, n1, M1, M2, M3, k){
  S1=seq(0, 1, length.out=M1)
  S2=seq(0, 1, length.out=M2)
  S3=seq(0, 1, length.out=M3)
  
  
  
  df0=c(2, 3, 4, 5, 6, 7, 8, 9, 10); df1=c(10,9,8,7,6,5,4,3,2)
  ncp0=rep(-0.3, 9); ncp1=rep(0.3, 9)
  xi0=cbind(rt(n0, df0[1], ncp=ncp0[1]), rt(n0, df0[2], ncp=ncp0[2]), rt(n0, df0[3], ncp=ncp0[3]), rt(n0, df0[4], ncp=ncp0[4]), rt(n0, df0[4], ncp=ncp0[5]),
            rt(n0, df0[6], ncp=ncp0[6]), rt(n0, df0[7], ncp=ncp0[7]), rt(n0, df0[8], ncp=ncp0[8]), rt(n0, df0[9], ncp=ncp0[9]))
  xi1=cbind(rt(n1, df1[1], ncp=ncp1[1]), rt(n1, df1[2], ncp=ncp1[2]), rt(n1, df1[3], ncp=ncp1[3]), rt(n1, df1[4], ncp=ncp1[4]), rt(n1, df1[4], ncp=ncp1[5]),
            rt(n1, df1[6], ncp=ncp1[6]), rt(n1, df1[7], ncp=ncp1[7]), rt(n1, df1[8], ncp=ncp1[8]), rt(n1, df1[9], ncp=ncp1[9]))
  
  
  
  error0 = matrix(0,n0,9)
  error1 = matrix(0,n1,9)
  
  error0[,2*k-1]=rnorm(n0,0,1)
  error1[,2*k-1]=rnorm(n1,0,1)
  
  xi0 = xi0 + error0
  xi1 = xi1 + error1
  
  
  SS1=rep(S1, M2*M3)
  SS2=rep(rep(S2, each=M1),M3)
  SS3=rep(S3, each=M1*M2)
  
  
  BB1=SS1; BB2=SS2; BB3=SS3 
  
  BB4=(SS1)*(SS2); BB5=(SS1)*(SS3); BB6=(SS2)*(SS3);  
  
  BB7=(SS1)^2; BB8=(SS2)^2; BB9=(SS3)^2  
  
  
  BB=rbind(BB1, BB2, BB3, BB4, BB5, BB6, BB7, BB8, BB9)
  
  X_0=as.matrix(xi0%*%BB)
  X_1=as.matrix(xi1%*%BB)
  
  label = c(rep(0,n0),rep(1,n1))
  
  list(X_0=X_0, X_1=X_1, label=label)
}








Data_8=function(n0, n1, M1, M2, M3, k){
  S1=seq(0, 1, length.out=M1)
  S2=seq(0, 1, length.out=M2)
  S3=seq(0, 1, length.out=M3)
  
  
  
  
  r0=c(0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7)
  
  
  df1=c(2,3,4,5,6,7,8,9,10)
  ncp1=c(3,3,3,3,3,3,3,3,3)
  
  
  
  
  xi0=cbind(rexp(n0, r0[1]), rexp(n0, r0[2]), rexp(n0, r0[3]), rexp(n0, r0[4]), rexp(n0, r0[5]),
            rexp(n0, r0[6]), rexp(n0, r0[7]), rexp(n0, r0[8]), rexp(n0, r0[9]))
  xi1=cbind(rt(n1, df1[1], ncp=ncp1[1]), rt(n1, df1[2], ncp=ncp1[2]), rt(n1, df1[3], ncp=ncp1[3]), rt(n1, df1[4], ncp=ncp1[4]), rt(n1, df1[4], ncp=ncp1[5]),
            rt(n1, df1[6], ncp=ncp1[6]), rt(n1, df1[7], ncp=ncp1[7]), rt(n1, df1[8], ncp=ncp1[8]), rt(n1, df1[9], ncp=ncp1[9]))
  
  
  error0 = matrix(0,n0,9)
  error1 = matrix(0,n1,9)
  
  error0[,2*k-1]=rnorm(n0,0,1)
  error1[,2*k-1]=rnorm(n1,0,1)
  
  xi0 = xi0 + error0
  xi1 = xi1 + error1
  
  
  SS1=rep(S1, M2*M3)
  SS2=rep(rep(S2, each=M1),M3)
  SS3=rep(S3, each=M1*M2)
  
  
  BB1=SS1; BB2=SS2; BB3=SS3 
  
  BB4=(SS1)*(SS2); BB5=(SS1)*(SS3); BB6=(SS2)*(SS3);  
  
  BB7=(SS1)^2; BB8=(SS2)^2; BB9=(SS3)^2  
  
  
  BB=rbind(BB1, BB2, BB3, BB4, BB5, BB6, BB7, BB8, BB9)
  
  X_0=as.matrix(xi0%*%BB)
  X_1=as.matrix(xi1%*%BB)
  
  label = c(rep(0,n0),rep(1,n1))
  
  list(X_0=X_0, X_1=X_1, label=label)
}
